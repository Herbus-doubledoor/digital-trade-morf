# -*- coding: utf-8 -*-
"""
数字贸易多指标预测：多输出随机森林（Multi-Output Random Forest, MORF）的从零实现与实证检验
=====================================================================================

运行环境: Python 3.9+   依赖: numpy, pandas, matplotlib, scikit-learn
运行方式: python morf_digital_trade.py

文件结构:
    1. 数据层   —— 数字贸易多指标体系 + 校准模拟面板生成器(可替换为真实数据 CSV)
    2. 特征层   —— 对数增长率特征(平稳化) / 水平值特征(消融对照)
    3. 算法层   —— 多输出 CART 回归树、多输出随机森林(纯 numpy 实现)
    4. 基准层   —— 随机游走、VAR(1)、逐指标独立随机森林、梯度提升树
    5. 评估层   —— 滚动 origin 多步向前预测；MAE / RMSE / MAPE；联合建模 vs 独立建模

说明: 跨境电商月度进出口、数字服务贸易月度额等指标目前缺乏公开、统一的月度序列，
      实证部分使用"按公开年度统计量级校准"的模拟面板做方法验证(随机种子固定，完全可复现)。
      将真实数据整理为 月份×指标 的 CSV 后调用 load_panel() 即可替换，其余代码无需改动。
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

# ----------------------------------------------------------------------------- 全局设置
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

RNG_SEED = 20261208
N_EST = 120          # 森林规模
MAX_DEPTH = 7
MIN_LEAF = 3
MAX_FEAT = 0.6

# 六个数字贸易指标: (代码, 名称, 单位, 期初基准值, 年均对数增速, 季节影响强度)
INDICATORS = [
    ("cbec_ex",  "跨境电商进出口额",       "亿元",   980.0, 0.132, 1.05),
    ("dsvc",     "数字服务贸易额",         "亿元",  1450.0, 0.108, 1.00),
    ("ddel_ex",  "可数字化交付服务出口额", "亿美元", 105.0, 0.145, 1.00),
    ("dord_im",  "数字订购贸易进口额",     "亿元",   300.0, 0.098, 1.00),
    ("dpay",     "跨境电子支付结算额",     "亿元",   520.0, 0.176, 1.05),
    ("deti",     "数字贸易发展指数",       "点",      62.0, 0.020, 1.00),
]
CODES = [x[0] for x in INDICATORS]
NAMES = [x[1] for x in INDICATORS]
UNITS = [x[2] for x in INDICATORS]


# ============================================================== 1. 数据层
def month_season(month: int) -> float:
    """月度季节因子: 跨境电商与跨境支付在年末冲高、2 月因春节回落"""
    table = {1: 0.96, 2: 0.86, 3: 1.00, 4: 0.98, 5: 1.01, 6: 1.02,
             7: 0.99, 8: 1.00, 9: 1.03, 10: 1.04, 11: 1.14, 12: 1.12}
    return table[month]


def simulate_panel(periods: int = 96, seed: int = RNG_SEED) -> pd.DataFrame:
    """生成可复现的数字贸易多指标月度面板(2018-01 起共 96 个月)

    结构: 共同因子(全球数字需求/数字基础设施, AR(1)) + 个体因子(AR(1)) +
          确定性趋势 + 季节项 + 两次政策冲击 + 观测噪声
    参数取自公开年度统计的量级(如跨境电商进出口年规模、数字服务贸易年规模),
    仅用于方法验证, 不构成对真实路径的刻画。
    """
    rng = np.random.default_rng(seed)
    t = np.arange(periods)
    dates = pd.date_range("2018-01-01", periods=periods, freq="MS")

    f_common = np.zeros(periods)
    for i in range(1, periods):
        f_common[i] = 0.82 * f_common[i - 1] + rng.normal(0, 0.022)

    policy = np.zeros(periods)
    policy[48:] += 0.028      # 2022-01 跨境电商综试区扩容
    policy[78:] += 0.019      # 2024-07 数字贸易改革创新发展的政策效应

    data = {}
    for k, (code, name, unit, base, g, amp) in enumerate(INDICATORS):
        idio = np.zeros(periods)
        for i in range(1, periods):
            idio[i] = 0.55 * idio[i - 1] + rng.normal(0, 0.018 + 0.004 * k)
        load = 0.75 if k in (0, 4) else (0.55 if k in (1, 2) else 0.40)
        seas = np.array([month_season(d.month) for d in dates]) ** amp
        level = (base * np.exp(g * t / 12.0) * seas
                 * np.exp(load * f_common + idio + policy * (1.0 + 0.1 * k)))
        level = level * (1 + rng.normal(0, 0.012, periods))
        data[code] = np.round(level, 2)

    df = pd.DataFrame(data, index=dates)
    df.index.name = "month"
    return df


def load_panel(csv_path: str) -> pd.DataFrame:
    """读取真实数据: 第一列为月份(YYYY-MM), 其余列列名须与 CODES 一致"""
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    missing = [c for c in CODES if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少指标列: {missing}")
    return df[CODES].astype(float)


# ============================================================== 2. 特征层
FEATURE_LAGS = (1, 2, 3)


def build_features(X: np.ndarray, mode: str = "growth"):
    """构造预测特征

    mode="growth": 以对数增长率(log 差分)为特征, 属平稳序列, 可避免树模型无法外推趋势的缺陷
    mode="level" : 以各指标水平值滞后为特征, 作为消融对照
    返回 (F, origins, names)；origins 为可用作预测起点的时点下标
    """
    T, n = X.shape
    logX = np.log(X)
    G = np.diff(logX, axis=0)          # G[i] = logX[i+1] - logX[i]
    lags = FEATURE_LAGS
    start = max(lags) + 1

    rows, origins = [], []
    for t in range(start, T - 1):
        f = []
        if mode == "growth":
            for L in lags:
                f.extend(G[t - L])
            win = G[t - lags[0]:t]     # 最近 3 期增长率
            f.extend(win.mean(axis=0))
            f.extend(win.std(axis=0, ddof=0))
        else:
            for L in lags:
                f.extend(logX[t - L + 1])
            win = logX[t - lags[0] + 1:t + 1]
            f.extend(win.mean(axis=0))
            f.extend(win.std(axis=0, ddof=0))
        m = (t % 12) + 1
        f.extend([np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)])
        rows.append(f)
        origins.append(t)

    names = []
    for L in lags:
        names += [f"{c}_g{L}" if mode == "growth" else f"{c}_L{L}" for c in CODES]
    names += [f"{c}_ma3" for c in CODES] + [f"{c}_sd3" for c in CODES] + ["sin_m", "cos_m"]
    return np.asarray(rows, dtype=float), np.array(origins), names


def make_target(logX: np.ndarray, origins: np.ndarray, h: int):
    """h 步累计对数增长: log X(t+h) - log X(t)"""
    return logX[origins + h] - logX[origins]


# ============================================================== 3. 算法层
def _sse(Y: np.ndarray) -> float:
    """多输出节点总离差平方和: Σ_j [Σy² − (Σy)²/n]"""
    n = Y.shape[0]
    return float((Y ** 2).sum() - ((Y.sum(axis=0) ** 2).sum()) / n)


class MultiOutputTree:
    """多输出 CART 回归树

    与单输出 CART 的唯一差别在分裂准则: 以 p 个目标的总 SSE 下降量衡量切分优劣
        ΔSSE = SSE(parent) − [SSE(left) + SSE(right)]
    因此一次切分同时照顾 k 个指标的联合方差, 这是"联合建模"能利用指标间相关性的来源。
    叶子取落入样本的目标均值向量。
    """

    def __init__(self, max_depth=7, min_samples_leaf=3, max_features=0.6,
                 n_thresholds=32, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_thresholds = n_thresholds
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.root = None
        self.importances_ = None

    def fit(self, X, Y):
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        self.n_features_ = X.shape[1]
        self.importances_ = np.zeros(self.n_features_)
        idx = np.arange(X.shape[0])
        self.root = self._build(X, Y, idx, 0)
        s = self.importances_.sum()
        if s > 0:
            self.importances_ /= s
        return self

    def _leaf(self, y):
        return {"leaf": True, "value": y.mean(axis=0)}

    def _build(self, X, Y, idx, depth):
        y = Y[idx]
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf or _sse(y) <= 1e-12:
            return self._leaf(y)
        gain, feat, thr = self._best_split(X, Y, idx)
        if feat is None or gain <= 1e-12:
            return self._leaf(y)
        mask = X[idx, feat] <= thr
        if mask.sum() < self.min_samples_leaf or (~mask).sum() < self.min_samples_leaf:
            return self._leaf(y)
        self.importances_[feat] += gain * len(idx) / X.shape[0]
        return {"leaf": False, "feat": feat, "thr": thr,
                "left": self._build(X, Y, idx[mask], depth + 1),
                "right": self._build(X, Y, idx[~mask], depth + 1)}

    def _best_split(self, X, Y, idx):
        n = len(idx)
        y = Y[idx]
        parent = _sse(y)
        k = max(1, int(np.ceil(self.max_features * self.n_features_)))
        feats = self.rng.choice(self.n_features_, size=k, replace=False)
        lo, hi = self.min_samples_leaf, n - self.min_samples_leaf
        if hi <= lo:
            return 0.0, None, None

        best_gain, best_f, best_t = 0.0, None, None
        for j in feats:
            x = X[idx, j]
            order = np.argsort(x, kind="mergesort")
            xs, ys = x[order], y[order]
            cs, cs2 = np.cumsum(ys, axis=0), np.cumsum(ys ** 2, axis=0)
            tot, tot2 = cs[-1], cs2[-1]
            n_cand = min(self.n_thresholds, hi - lo)
            if n_cand <= 0:
                continue
            ks = np.unique(np.linspace(lo, hi - 1, n_cand).astype(int))
            for kk in ks:
                if xs[kk] == xs[kk + 1]:
                    continue
                nl, nr = kk + 1, n - kk - 1
                sse_l = cs2[kk].sum() - (cs[kk] ** 2).sum() / nl
                sse_r = (tot2 - cs2[kk]).sum() - ((tot - cs[kk]) ** 2).sum() / nr
                gain = parent - sse_l - sse_r
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, j, 0.5 * (xs[kk] + xs[kk + 1])
        return best_gain, best_f, best_t

    def _pred_one(self, x, node):
        while not node["leaf"]:
            node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
        return node["value"]

    def predict(self, X):
        return np.asarray([self._pred_one(x, self.root) for x in X])


class MultiOutputRandomForest:
    """多输出随机森林: 自助采样 + 随机特征子空间 + 多输出 CART

        ŷ(x) = (1/B) Σ_{b=1..B} T_b(x)
    """

    def __init__(self, n_estimators=N_EST, max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF,
                 max_features=MAX_FEAT, n_thresholds=32, random_state=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_thresholds = n_thresholds
        self.random_state = random_state

    def fit(self, X, Y):
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        self.trees_, self.importances_ = [], np.zeros(X.shape[1])
        for b in range(self.n_estimators):
            boot = rng.integers(0, n, n)
            tree = MultiOutputTree(self.max_depth, self.min_samples_leaf, self.max_features,
                                   self.n_thresholds,
                                   rng=np.random.default_rng(self.random_state + b + 1)
                                   ).fit(X[boot], Y[boot])
            self.trees_.append(tree)
            self.importances_ += tree.importances_
        self.importances_ /= max(1, len(self.trees_))
        return self

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees_], axis=0)


class IndependentRandomForest:
    """对照: 逐指标各训练一棵单输出随机森林, 不使用指标间的相关结构"""""

    def __init__(self, n_estimators=N_EST, max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF,
                 max_features=MAX_FEAT, random_state=0):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth,
                       min_samples_leaf=min_samples_leaf, max_features=max_features)
        self.random_state = random_state

    def fit(self, X, Y):
        self.models_ = []
        for j in range(Y.shape[1]):
            # n_jobs=1：数据量很小（n≈80），多线程无收益，且避免在 Streamlit/云端环境下
            # joblib 子进程反复重建导致的 "KeyError: 'warnings'" 报错
            rf = RandomForestRegressor(random_state=self.random_state + j, n_jobs=1, **self.kw)
            rf.fit(X, Y[:, j])
            self.models_.append(rf)
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models_])


# ============================================================== 4. 基准层
class VAR1:
    """一阶向量自回归, 建模对象为对数增长率: g_t = c + A g_{t-1} + e_t, 逐方程 OLS"""

    def fit(self, G):
        Z = np.column_stack([np.ones(len(G) - 1), G[:-1]])
        self.coef_, *_ = np.linalg.lstsq(Z, G[1:], rcond=None)
        return self

    def forecast(self, g_last, h):
        """返回 h 步累计对数增长"""
        cur, acc = g_last.copy(), np.zeros_like(g_last)
        for _ in range(h):
            cur = self.coef_[0] + cur @ self.coef_[1:]
            acc += cur
        return acc


class GBDTMulti:
    """对照: 梯度提升树(逐指标), sklearn MultiOutputRegressor 包装"""

    def __init__(self, random_state=0):
        self.random_state = random_state

    def fit(self, X, Y):
        base = GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.06,
                                         subsample=0.8, random_state=self.random_state)
        self.model_ = MultiOutputRegressor(base).fit(X, Y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


# ============================================================== 5. 评估层
def metrics(y_true, y_pred):
    mae = np.abs(y_true - y_pred).mean(axis=0)
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean(axis=0))
    mape = (np.abs((y_true - y_pred) / y_true)).mean(axis=0) * 100
    return mae, rmse, mape


def rolling_evaluation(df: pd.DataFrame, horizons=(1, 3, 6), n_origins=12,
                       mode: str = "growth", models=("MORF", "RF-Indep", "GBDT", "VAR1", "RW"),
                       forest_params: dict = None, seed: int = RNG_SEED):
    """滚动 origin 多步向前预测

    对每个预测起点 t, 仅使用 t 及之前的信息训练, 预测 t+h 期的水平值;
    增长率建模时  ŷ(t+h) = y(t) · exp(ĝ_h),  ĝ_h 为 h 步累计对数增长的预测值。

    forest_params: 传入森林超参(树数/深度/叶最小样本/特征比例/候选阈值), 供交互界面"修改重算"使用;
                   为 None 时使用模块默认值, 与论文第5章结果完全一致。
    """
    fp = dict(forest_params or {})
    rng_seed = int(fp.pop("random_state", seed))
    fp_indep = {k: v for k, v in fp.items() if k != "n_thresholds"}
    X = df[CODES].to_numpy(dtype=float)
    logX = np.log(X)
    G = np.diff(logX, axis=0)
    F, origins, _ = build_features(X, mode=mode)
    T = len(X)
    rows = []

    for h in horizons:
        for t in origins:
            if t + h > T - 1 or t < T - n_origins - h:
                continue
            tr = (origins + h < t)                     # 训练样本: 目标期早于预测起点
            if tr.sum() < 40:
                continue
            Xtr = F[tr]
            Ytr = make_target(logX, origins[tr], h)    # 累计对数增长
            xte = F[origins == t]
            if len(xte) == 0:
                continue

            pred_g = {}
            if "MORF" in models:
                pred_g["MORF"] = MultiOutputRandomForest(random_state=rng_seed,
                                                         **fp).fit(Xtr, Ytr).predict(xte)[0]
            if "RF-Indep" in models:
                pred_g["RF-Indep"] = IndependentRandomForest(random_state=rng_seed,
                                                             **fp_indep).fit(Xtr, Ytr).predict(xte)[0]
            if "GBDT" in models:
                pred_g["GBDT"] = GBDTMulti(random_state=rng_seed).fit(Xtr, Ytr).predict(xte)[0]
            if "VAR1" in models:
                pred_g["VAR1"] = VAR1().fit(G[:t]).forecast(G[t - 1], h)
            if "RW" in models:
                pred_g["RW"] = np.zeros(len(CODES))    # 随机游走: 期望增长为 0

            y_true = X[t + h]
            for m, pg in pred_g.items():
                yhat = X[t] * np.exp(pg)
                row = {"horizon": h, "origin": t, "date": df.index[t + h], "model": m}
                for j, c in enumerate(CODES):
                    row[c] = yhat[j]
                    row[f"true_{c}"] = y_true[j]
                rows.append(row)
    return pd.DataFrame(rows)


def aggregate(res: pd.DataFrame):
    """汇总为 模型×步长 与 模型×步长×指标 两张误差表"""
    out_h, out_i = [], []
    for (m, h), g in res.groupby(["model", "horizon"]):
        yt = g[[f"true_{c}" for c in CODES]].to_numpy()
        yp = g[CODES].to_numpy()
        mae, rmse, mape = metrics(yt, yp)
        scale = np.abs(yt).mean(axis=0)
        out_h.append({"model": m, "horizon": h,
                      "MAE_mean": mae.mean(), "RMSE_mean": rmse.mean(),
                      "MAPE_mean": mape.mean(),
                      "nMAE_mean": float((mae / scale).mean() * 100)})
        for j, c in enumerate(CODES):
            out_i.append({"model": m, "horizon": h, "indicator": NAMES[j],
                          "MAE": float(mae[j]), "RMSE": float(rmse[j]), "MAPE": float(mape[j])})
    return pd.DataFrame(out_h), pd.DataFrame(out_i)


# ============================================================== 6. 绘图
MODEL_LABEL = {"MORF": "多输出随机森林(MORF)", "RF-Indep": "逐指标独立RF",
               "GBDT": "梯度提升树(GBDT)", "VAR1": "VAR(1)", "RW": "随机游走"}
MODEL_COLOR = {"MORF": "#1f4e79", "RF-Indep": "#2e8b57", "GBDT": "#c0504d",
               "VAR1": "#8064a2", "RW": "#8c8c8c"}


def plot_forecast(res, h=1):
    g = res[res.horizon == h]
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True)
    for ax, code, j in [(axes[0], "cbec_ex", 0), (axes[1], "ddel_ex", 2)]:
        d = g[g.model == "MORF"].sort_values("date")
        ax.plot(pd.to_datetime(d["date"]), d[f"true_{code}"], "k-", lw=1.9, label="实际值")
        for m in ["MORF", "GBDT", "VAR1", "RW"]:
            dm = g[g.model == m].sort_values("date")
            ax.plot(pd.to_datetime(dm["date"]), dm[code], lw=1.2,
                    ls="--" if m == "RW" else "-", color=MODEL_COLOR[m], label=MODEL_LABEL[m])
        ax.set_ylabel(f"{NAMES[j]}({UNITS[j]})", fontsize=9)
        ax.grid(alpha=0.25, ls=":")
        ax.tick_params(labelsize=8)
    axes[0].legend(loc="upper left", fontsize=7, ncol=3, frameon=False)
    axes[1].set_xlabel("预测目标月份", fontsize=9)
    fig.suptitle(f"一步向前预测: 实际值与各模型预测值（样本外滚动, h={h}）", fontsize=10)
    fig.tight_layout()
    p = os.path.join(FIG_DIR, "fig5_forecast.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_importance(model, fnames, top=12):
    imp = pd.Series(model.importances_, index=fnames).sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.barh(range(len(imp))[::-1], imp.values, color="#1f4e79", alpha=0.88, height=0.65)
    ax.set_yticks(range(len(imp))[::-1])
    ax.set_yticklabels(imp.index, fontsize=8)
    ax.set_xlabel("归一化不纯度减少量（变量贡献度）", fontsize=9)
    ax.set_title("多输出随机森林的变量重要性（Top 12）", fontsize=10)
    ax.grid(axis="x", alpha=0.25, ls=":")
    fig.tight_layout()
    p = os.path.join(FIG_DIR, "fig6_importance.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_horizon(err_h):
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for m in ["MORF", "RF-Indep", "GBDT", "VAR1", "RW"]:
        d = err_h[err_h.model == m].sort_values("horizon")
        if len(d) == 0:
            continue
        ax.plot(d["horizon"], d["MAPE_mean"], "o-", color=MODEL_COLOR[m],
                label=MODEL_LABEL[m], lw=1.6, ms=5)
    ax.set_xlabel("预测步长 h（月）", fontsize=9)
    ax.set_ylabel("跨指标平均 MAPE（%）", fontsize=9)
    ax.set_xticks(sorted(err_h.horizon.unique()))
    ax.grid(alpha=0.25, ls=":")
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("预测误差随预测步长的变化", fontsize=10)
    fig.tight_layout()
    p = os.path.join(FIG_DIR, "fig7_horizon.png")
    fig.savefig(p)
    plt.close(fig)
    return p


# ============================================================== 7. 主流程
def main():
    df = simulate_panel()
    df.to_csv(os.path.join(RES_DIR, "panel_simulated.csv"), encoding="utf-8-sig")
    print(f"[数据] 面板 {df.shape[0]} 期 × {df.shape[1]} 指标, {df.index[0]:%Y-%m} ~ {df.index[-1]:%Y-%m}")

    # ---- 主实验: 增长率建模
    res = rolling_evaluation(df, mode="growth")
    res.to_csv(os.path.join(RES_DIR, "rolling_predictions.csv"), index=False, encoding="utf-8-sig")
    err_h, err_i = aggregate(res)
    err_h.to_csv(os.path.join(RES_DIR, "metrics_by_horizon.csv"), index=False, encoding="utf-8-sig")
    err_i.to_csv(os.path.join(RES_DIR, "metrics_by_indicator.csv"), index=False, encoding="utf-8-sig")
    print("\n[主实验] 跨指标平均 MAPE(%) —— 增长率建模")
    print(err_h.pivot(index="model", columns="horizon", values="MAPE_mean").round(2).to_string())
    print("\n[主实验] 跨指标平均 MAE")
    print(err_h.pivot(index="model", columns="horizon", values="MAE_mean").round(1).to_string())

    # ---- 消融: 水平值直接建模(仅 MORF / RW)
    res_lv = rolling_evaluation(df, mode="level", models=("MORF", "RW"))
    err_lv, _ = aggregate(res_lv)
    err_lv["spec"] = "水平值建模"
    err_h2 = err_h.copy()
    err_h2["spec"] = "增长率建模"
    ablation = pd.concat([err_h2, err_lv], ignore_index=True)
    ablation.to_csv(os.path.join(RES_DIR, "ablation_level_vs_growth.csv"), index=False, encoding="utf-8-sig")
    print("\n[消融] 水平值建模 vs 增长率建模 (MAPE)")
    print(ablation.pivot_table(index=["spec", "model"], columns="horizon",
                              values="MAPE_mean").round(2).to_string())

    # ---- 全样本拟合一次, 取变量重要性与拟合优度
    X = df[CODES].to_numpy(dtype=float)
    logX = np.log(X)
    F, origins, fnames = build_features(X, mode="growth")
    h = 1
    mask = origins + h < len(X)
    Xtr = F[mask]
    Ytr = make_target(logX, origins[mask], h)
    morf = MultiOutputRandomForest(random_state=RNG_SEED).fit(Xtr, Ytr)
    fit_pred = morf.predict(Xtr)
    r2 = 1 - ((Ytr - fit_pred) ** 2).sum(axis=0) / ((Ytr - Ytr.mean(axis=0)) ** 2).sum(axis=0)

    p5 = plot_forecast(res, h=1)
    p6 = plot_importance(morf, fnames)
    p7 = plot_horizon(err_h)

    summary = {
        "panel_shape": list(df.shape),
        "period": [str(df.index[0].date()), str(df.index[-1].date())],
        "n_origins": int(res[res.horizon == 1].origin.nunique()),
        "r2_in_sample_growth": {k: round(float(v), 4) for k, v in zip(NAMES, r2)},
        "mape_growth": {m: {str(hh): round(float(err_h[(err_h.model == m) & (err_h.horizon == hh)]["MAPE_mean"].iloc[0]), 3)
                            for hh in sorted(err_h.horizon.unique())}
                        for m in err_h.model.unique()},
        "mae_growth": {m: {str(hh): round(float(err_h[(err_h.model == m) & (err_h.horizon == hh)]["MAE_mean"].iloc[0]), 2)
                           for hh in sorted(err_h.horizon.unique())}
                       for m in err_h.model.unique()},
        "improvement_vs_rw_pct": {
            str(hh): round(float(100 * (1 - err_h[(err_h.model == "MORF") & (err_h.horizon == hh)]["MAPE_mean"].iloc[0]
                                       / err_h[(err_h.model == "RW") & (err_h.horizon == hh)]["MAPE_mean"].iloc[0])), 2)
            for hh in sorted(err_h.horizon.unique())},
        "improvement_indep_vs_joint_pct": {
            str(hh): round(float(100 * (1 - err_h[(err_h.model == "MORF") & (err_h.horizon == hh)]["MAPE_mean"].iloc[0]
                                       / err_h[(err_h.model == "RF-Indep") & (err_h.horizon == hh)]["MAPE_mean"].iloc[0])), 2)
            for hh in sorted(err_h.horizon.unique())},
        "top_features": pd.Series(morf.importances_, index=fnames).sort_values(ascending=False).head(8).round(4).to_dict(),
        "figures": [os.path.basename(x) for x in (p5, p6, p7)],
    }
    with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n[样本内拟合 R^2 · 增长率]")
    for k, v in summary["r2_in_sample_growth"].items():
        print(f"  {k}: {v:.3f}")
    print("\n[TOP 变量]")
    for k, v in summary["top_features"].items():
        print(f"  {k}: {v:.4f}")
    print("\n[输出] results/ 与 figures/ 已生成")


if __name__ == "__main__":
    main()