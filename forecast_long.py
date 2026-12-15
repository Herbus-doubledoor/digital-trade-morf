# -*- coding: utf-8 -*-
"""
长期预测与年度回测（Long-horizon Forecast & Annual Backtest）
==============================================================
把论文第 4 章的 1/3/6 步滚动实验，扩展到“整年 12 步”和“两年 24 步”。

结构上分成两段，这是本模块的关键设计：

    fit_raw()        训练：对每个步长 h 单独训练一个多输出森林，得到原始累计增长 p 与
                     收缩基准 mu。只依赖数据与森林超参，结果可存盘（results/raw_*.csv）。
    reconstruct()    重构：把 p、mu 按“收缩系数 → 年度锚点 → 季节形状 → 基准窗口”
                     组装成一条水平值路径。纯后处理，毫秒级。

因此交互界面上的“收缩强度 / 锚点窗口 / 季节窗口”三个选项可以实时重算，
而“树的数量 / 深度”这类需要重训的参数只在命令行重跑。

方法（讲的时候按这个顺序）：

  ① 多步直接预测：每个 h 单独训练，不把预测值喂回模型，24 步内无误差累积。
  ② 远期收缩：ĝ_h = λ_h·p_h + (1−λ_h)·μ_h，λ_h = max(floor, exp(−(h−1)/18))。
  ③ 锚点 + 季节：年度锚点（h=12 的累计增长）线性插值，叠加历史月度季节偏差；
     基准取最近 k 个月“去季节”后的均值，抵消单月异常。

运行：  python forecast_long.py          # 重训 + 存盘 + 出图
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from morf_digital_trade import (
    CODES, NAMES, UNITS, RNG_SEED, simulate_panel, build_features, make_target,
    MultiOutputRandomForest,
)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

PARAMS = dict(n_estimators=120, max_depth=7, min_samples_leaf=3,
              max_features=0.6, n_thresholds=32)
SEED = RNG_SEED

LAM_FLOOR = 0.35      # 收缩系数下限（可调）
LAM_SCALE = 18.0      # 收缩速度
ANCHOR_K = 3          # 基准窗口（可调）
SEASON_YEARS = 5      # 季节窗口（可调）
MIN_TRAIN = 20
LAST_MONTH = 95       # 2025-12 的下标

# 需要预计算原始输出的起点：2025-12 用于预测，其余三个用于年度回测
ORIGINS = {"t95": (95, 24), "t59": (59, 12), "t71": (71, 12), "t83": (83, 12)}


# --------------------------------------------------------------------- 基础工具
def _feature_row(X: np.ndarray, t: int) -> np.ndarray:
    """按 build_features(growth) 完全相同的公式，为任意时点 t 构造一行特征。

    build_features 只覆盖到 T-2（要配对目标值），而预测 2026 年必须用最后一期的特征。
    """
    logX = np.log(X)
    G = np.diff(logX, axis=0)
    f = []
    for L in (1, 2, 3):
        f.extend(G[t - L])
    win = G[t - 1:t]          # 与 build_features 逐位一致：lags[0]=1
    f.extend(win.mean(axis=0))
    f.extend(win.std(axis=0, ddof=0))
    m = (t % 12) + 1
    f.extend([np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)])
    return np.asarray(f, dtype=float)


def _shrink_lambda(h: int, floor: float = LAM_FLOOR, scale: float = LAM_SCALE) -> float:
    return max(float(floor), float(np.exp(-(h - 1) / scale)))


def _season_profile(X: np.ndarray, t_end: int, years: int = SEASON_YEARS) -> np.ndarray:
    """历史月度对数季节偏差（12×6，各月均值为 0）

    先减去 12 期中心移动平均去趋势，再按月份平均。
    树模型在长步长上会把季节振幅抹平，直接用它逐月输出，从季节高点出发会抬高整条路径。
    """
    lo = max(0, t_end - 12 * years + 1)
    sub = np.log(X[lo:t_end + 1])
    n = X.shape[1]
    trend = np.full_like(sub, np.nan)
    for j in range(n):
        s = pd.Series(sub[:, j]).rolling(12, center=True, min_periods=6).mean()
        trend[:, j] = s.to_numpy()
    dev = sub - trend
    months = np.array([(t % 12) + 1 for t in range(lo, t_end + 1)])
    prof = np.zeros((12, n))
    for m in range(1, 13):
        mask = months == m
        prof[m - 1] = np.nanmean(dev[mask], axis=0) if mask.any() else 0.0
    prof -= prof.mean(axis=0)
    return prof


# --------------------------------------------------------------------- 训练段
def fit_raw(X: np.ndarray, t0: int, H: int, params: dict = None, seed: int = SEED):
    """对 h=1..H 分别训练，返回原始累计增长与收缩基准（不含任何后处理）"""
    prm = dict(PARAMS if params is None else params)
    logX = np.log(X)
    F, origins, _ = build_features(X, mode="growth")
    T, n = X.shape
    xte = _feature_row(X, t0)[None, :]

    P = np.zeros((H, n)); MU = np.zeros((H, n)); N = np.zeros(H, dtype=int)
    for h in range(1, H + 1):
        keep = (origins + h < t0) & (origins + h <= T - 1)
        if keep.sum() < MIN_TRAIN:
            raise ValueError(f"h={h} 训练样本仅 {keep.sum()} 个，不足以训练")
        Xtr, Ytr = F[keep], make_target(logX, origins[keep], h)
        model = MultiOutputRandomForest(random_state=seed, **prm).fit(Xtr, Ytr)
        P[h - 1] = model.predict(xte)[0]
        # 收缩基准取最近 60 个起点，避免把 2018—2020 的高增速带进来
        MU[h - 1] = (Ytr[-60:].mean(axis=0) if len(Ytr) > 60 else Ytr.mean(axis=0))
        N[h - 1] = int(keep.sum())
    return dict(p=P, mu=MU, n_train=N)


# --------------------------------------------------------------------- 重构段
def reconstruct(X: np.ndarray, t0: int, H: int, p: np.ndarray, mu: np.ndarray,
                lam_floor: float = LAM_FLOOR, lam_scale: float = LAM_SCALE,
                anchor_k: int = ANCHOR_K, season_years: int = SEASON_YEARS,
                reshape: bool = True):
    """把原始输出组装成水平值路径（纯后处理，毫秒级）"""
    H = int(H)
    lam = np.array([_shrink_lambda(h, lam_floor, lam_scale) for h in range(1, H + 1)])
    g_hat = lam[:, None] * p[:H] + (1 - lam[:, None]) * mu[:H]
    g_path = g_hat.copy()

    if reshape:
        prof = _season_profile(X, t0, years=season_years)
        m0 = (t0 % 12) + 1
        a12 = g_hat[min(11, H - 1)].copy()
        a24 = g_hat[H - 1].copy()
        for h in range(1, H + 1):
            if h <= 12:
                g_lin = a12 * (h / 12.0)
            else:
                g_lin = a12 + (a24 - a12) * ((h - 12) / max(1, H - 12))
            m = ((m0 - 1 + h) % 12) + 1
            g_path[h - 1] = g_lin + (prof[m - 1] - prof[m0 - 1])

        if anchor_k and anchor_k > 1:
            num = [X[t0 - i] / np.exp(prof[((t0 - i) % 12)]) for i in range(int(anchor_k))]
            lvl = np.mean(num, axis=0)
            base = X[t0] / np.exp(prof[m0 - 1])
            g_path += np.log(lvl / base)[None, :]

    return dict(path=X[t0] * np.exp(g_path), g_hat=g_hat, g_path=g_path, lam=lam)


def direct_path(X: np.ndarray, t0: int, H: int, params: dict = None, seed: int = SEED,
                shrink: bool = True, reshape: bool = True, anchor_k: int = ANCHOR_K):
    """训练 + 重构（兼容旧接口）"""
    raw = fit_raw(X, t0, H, params=params, seed=seed)
    floor = LAM_FLOOR if shrink else 1.0
    out = reconstruct(X, t0, H, raw["p"], raw["mu"], lam_floor=floor,
                      anchor_k=anchor_k, reshape=reshape)
    out.update(n_train=raw["n_train"])
    return out


# --------------------------------------------------------------------- 原始输出存取
def export_raw(df: pd.DataFrame, params: dict = None, seed: int = SEED) -> dict:
    """预计算并保存四个起点的原始输出，供界面做秒级后处理"""
    X = df[CODES].to_numpy(dtype=float)
    saved = {}
    for tag, (t0, H) in ORIGINS.items():
        raw = fit_raw(X, t0, H, params=params, seed=seed)
        cols = {"h": np.arange(1, H + 1), "n_train": raw["n_train"]}
        for j, c in enumerate(CODES):
            cols[f"p_{c}"] = raw["p"][:, j]
            cols[f"mu_{c}"] = raw["mu"][:, j]
        d = pd.DataFrame(cols)
        p = os.path.join(RES_DIR, f"raw_{tag}.csv")
        d.to_csv(p, index=False, encoding="utf-8-sig")
        saved[tag] = p
    return saved


def load_raws(dir_path: str = None) -> dict:
    """读取四个起点的原始输出；缺失返回 None"""
    d = dir_path or RES_DIR
    out = {}
    for tag, (t0, H) in ORIGINS.items():
        p = os.path.join(d, f"raw_{tag}.csv")
        if not os.path.exists(p):
            return None
        df = pd.read_csv(p)
        P = df[[f"p_{c}" for c in CODES]].to_numpy()
        MU = df[[f"mu_{c}" for c in CODES]].to_numpy()
        out[tag] = dict(t0=t0, H=H, p=P, mu=MU)
    return out


# --------------------------------------------------------------------- 评价
def metrics(y_true, y_pred):
    mae = np.abs(y_true - y_pred).mean(axis=0)
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean(axis=0))
    mape = (np.abs((y_true - y_pred) / y_true)).mean(axis=0) * 100
    return mae, rmse, mape


def backtest_metrics(bt: pd.DataFrame) -> pd.DataFrame:
    """每年每指标：月度 MAPE、年度合计误差、年末值误差、环比方向命中率"""
    out = []
    for y, g in bt.groupby("year"):
        for code, gc in g.groupby("code"):
            gc = gc.sort_values("h")
            pred, true = gc["pred"].to_numpy(), gc["true"].to_numpy()
            mape = np.abs((pred - true) / true).mean() * 100
            ann_err = (pred.sum() - true.sum()) / true.sum() * 100
            end_err = (pred[-1] - true[-1]) / true[-1] * 100
            seq_p = np.r_[gc["base"].iloc[0], pred]
            seq_t = np.r_[gc["base"].iloc[0], true]
            hit = (np.sign(np.diff(seq_p)) == np.sign(np.diff(seq_t))).mean() * 100
            out.append({"year": y, "code": code, "name": gc["name"].iloc[0],
                        "MAPE": mape, "annual_err": ann_err,
                        "year_end_err": end_err, "dir_hit": hit})
    return pd.DataFrame(out)


def interval_ratio(bt: pd.DataFrame, q=(10, 90)) -> pd.DataFrame:
    r = bt.assign(ratio=bt["true"] / bt["pred"])
    g = r.groupby("h")["ratio"].quantile([q[0] / 100, q[1] / 100]).unstack()
    g.columns = ["lo", "hi"]
    return g


# --------------------------------------------------------------------- 一键重建
def rebuild_all(df: pd.DataFrame, raws: dict, lam_floor: float = LAM_FLOOR,
                anchor_k: int = ANCHOR_K, season_years: int = SEASON_YEARS,
                lam_scale: float = LAM_SCALE):
    """给定时点原始输出，重算回测与 2026—2027 预测（毫秒级）"""
    X = df[CODES].to_numpy(dtype=float)
    dates = df.index

    # 1) 年度回测
    rows = []
    for tag, year in (("t59", 2023), ("t71", 2024), ("t83", 2025)):
        r = raws[tag]
        out = reconstruct(X, r["t0"], 12, r["p"], r["mu"], lam_floor,
                          lam_scale, anchor_k, season_years)
        path = out["path"]
        fd = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
        for h in range(12):
            for j, c in enumerate(CODES):
                rows.append({"year": year, "h": h + 1, "date": fd[h], "code": c,
                             "name": NAMES[j], "pred": float(path[h, j]),
                             "true": float(X[r["t0"] + h + 1, j]),
                             "base": float(X[r["t0"], j])})
    bt = pd.DataFrame(rows)
    bm = backtest_metrics(bt)

    # 2) 2026—2027 预测（区间取自上面的回测）
    r = raws["t95"]
    H = 24
    out = reconstruct(X, r["t0"], H, r["p"], r["mu"], lam_floor,
                      lam_scale, anchor_k, season_years)
    path = out["path"]
    iq = interval_ratio(bt)
    lo12, hi12 = float(iq.loc[12, "lo"]), float(iq.loc[12, "hi"])
    fd = pd.date_range("2026-01-01", periods=H, freq="MS")
    frows = []
    for h in range(H):
        hh = h + 1
        if hh <= 12:
            lo_f, hi_f = float(iq.loc[hh, "lo"]), float(iq.loc[hh, "hi"])
        else:
            k = np.sqrt(hh / 12.0)
            lo_f, hi_f = 1 - (1 - lo12) * k, 1 + (hi12 - 1) * k
        for j, c in enumerate(CODES):
            frows.append({"date": fd[h], "code": c, "name": NAMES[j], "unit": UNITS[j],
                          "h": hh, "pred": float(path[h, j]),
                          "lo": float(path[h, j] * lo_f), "hi": float(path[h, j] * hi_f)})
    fc = pd.DataFrame(frows)
    summ = annual_summary(fc, df)
    meta = pd.DataFrame({"h": np.arange(1, H + 1), "lambda": out["lam"]})
    return dict(fc=fc, bt=bt, bm=bm, summary=summ, meta=meta)


def annual_summary(fc: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """金额类指标用“年度合计”，指数类（deti）用“年均值”——指数求和没有经济含义"""
    X = df[CODES]
    rows = []
    for j, c in enumerate(CODES):
        is_idx = c == "deti"
        agg = (lambda s: s.mean()) if is_idx else (lambda s: s.sum())
        a25 = float(agg(X[c].iloc[-12:]))
        s26 = fc[(fc.code == c) & (fc.date.dt.year == 2026)]
        s27 = fc[(fc.code == c) & (fc.date.dt.year == 2027)]
        p26, p27 = agg(s26["pred"]), agg(s27["pred"])
        rows.append({
            "code": c, "name": NAMES[j], "unit": UNITS[j],
            "口径": "年均值" if is_idx else "年度合计",
            "2025实际": a25,
            "2026预测": p26, "2026同比%": (p26 / a25 - 1) * 100,
            "2026区间下": agg(s26["lo"]), "2026区间上": agg(s26["hi"]),
            "2027预测": p27, "2027同比%": (p27 / p26 - 1) * 100,
            "2027区间下": agg(s27["lo"]), "2027区间上": agg(s27["hi"]),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- 绘图
def fig_forecast_2027(df: pd.DataFrame, fc: pd.DataFrame,
                      codes=("cbec_ex", "ddel_ex", "deti")):
    n = len(codes)
    fig, axes = plt.subplots(n, 1, figsize=(7.6, 2.6 * n))
    axes = np.atleast_1d(axes)
    for ax, code in zip(axes, codes):
        j = CODES.index(code)
        hist = df[code].iloc[-37:]
        ax.plot(hist.index, hist.values, color="#222", lw=1.8, label="历史实际")
        f = fc[fc.code == code].sort_values("date")
        xs = pd.DatetimeIndex([df.index[LAST_MONTH]]).append(pd.DatetimeIndex(f["date"]))
        ys = np.r_[df[code].iloc[LAST_MONTH], f["pred"].to_numpy()]
        los = np.r_[df[code].iloc[LAST_MONTH], f["lo"].to_numpy()]
        his = np.r_[df[code].iloc[LAST_MONTH], f["hi"].to_numpy()]
        ax.plot(xs, ys, color="#1f4e79", lw=2.0, label="预测（2026—2027）")
        ax.fill_between(xs, los, his, color="#1f4e79", alpha=0.16, label="10%—90% 区间")
        ax.axvline(df.index[LAST_MONTH], color="#c0504d", lw=1.0, ls="--")
        ax.set_title(f"{NAMES[j]}（{UNITS[j]}）", fontsize=11, loc="left")
        ax.grid(alpha=0.28)
        if ax is axes[0]:
            ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=3)
    fig.suptitle("图 7  2026—2027 年六指标月度预测（起点 2025-12）", fontsize=12, y=1.0)
    fig.tight_layout()
    p = os.path.join(FIG_DIR, "fig7_forecast_2027.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_annual_backtest(bt: pd.DataFrame, code: str = "cbec_ex"):
    j = CODES.index(code)
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    colors = {2023: "#8c8c8c", 2024: "#2e8b57", 2025: "#1f4e79"}
    for y, g in bt[bt.code == code].groupby("year"):
        g = g.sort_values("h")
        x = np.arange(1, 13)
        ax.plot(x, g["true"].to_numpy(), color=colors[y], lw=2.0, label=f"{y} 实际")
        ax.plot(x, g["pred"].to_numpy(), color=colors[y], lw=1.3, ls="--",
                marker="o", ms=3.5, label=f"{y} 预测")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([f"{m}月" for m in range(1, 13)])
    ax.set_title(f"{NAMES[j]}：三个年度的年度回测（虚线=预测，实线=实际）", fontsize=11, loc="left")
    ax.set_ylabel(UNITS[j])
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    p = os.path.join(FIG_DIR, "fig8_annual_backtest.png")
    fig.savefig(p)
    plt.close(fig)
    return p


# --------------------------------------------------------------------- 主流程
def run(save: bool = True, verbose: bool = True):
    df = simulate_panel(periods=96, seed=SEED)
    if save:
        export_raw(df)
    raws = load_raws()
    R = rebuild_all(df, raws)
    fc, bt, bm, summ = R["fc"], R["bt"], R["bm"], R["summary"]

    if save:
        fc.to_csv(os.path.join(RES_DIR, "forecast_2026_2027.csv"), index=False, encoding="utf-8-sig")
        bt.to_csv(os.path.join(RES_DIR, "annual_backtest.csv"), index=False, encoding="utf-8-sig")
        summ.to_csv(os.path.join(RES_DIR, "annual_summary.csv"), index=False, encoding="utf-8-sig")
        bm.to_csv(os.path.join(RES_DIR, "annual_backtest_metrics.csv"), index=False, encoding="utf-8-sig")
        R["meta"].to_csv(os.path.join(RES_DIR, "forecast_meta.csv"), index=False, encoding="utf-8-sig")
        fig_forecast_2027(df, fc)
        fig_annual_backtest(bt)

    if verbose:
        pd.set_option("display.width", 170)
        pd.set_option("display.max_columns", 30)
        print("=" * 88)
        print("年度回测：以 y-1 年 12 月为起点，预测整年 12 个月（训练不含该年任何数据）")
        print("=" * 88)
        print("\n【月度 MAPE %】\n", bm.pivot(index="name", columns="year", values="MAPE").round(2))
        print("\n【年度合计相对误差 %】\n", bm.pivot(index="name", columns="year", values="annual_err").round(2))
        print("\n【月度环比方向命中率 %】\n", bm.pivot(index="name", columns="year", values="dir_hit").round(1))
        print("\n三年平均：月度 MAPE %.2f%%，年度合计误差绝对值均值 %.2f%%，方向命中率 %.1f%%"
              % (bm.MAPE.mean(), bm.annual_err.abs().mean(), bm.dir_hit.mean()))
        print("\n" + "=" * 88)
        print("2027 年预测（年度口径）")
        print("=" * 88)
        show = summ.copy()
        for c in show.columns:
            if show[c].dtype.kind == "f":
                show[c] = show[c].round(1)
        print(show.to_string(index=False))
    return dict(fc=fc, bt=bt, summary=summ, metrics=bm, meta=R["meta"], panel=df)


if __name__ == "__main__":
    run()