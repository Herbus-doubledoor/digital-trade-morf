# -*- coding: utf-8 -*-
"""
数字贸易多指标预测 · 交互式算法演示系统
============================================================
本文件只负责"界面与交互"，全部计算与绘图能力来自两个独立的功能模块：

    morf_digital_trade.py   数据生成 / 特征构造 / 多输出随机森林 / 基准模型 / 滚动评估
    make_figures.py         文献综述类图表（概念模型、PRISMA 流程、分布、热力图）

启动方式：
    streamlit run app.py

界面结构（左侧边栏选择模块，不同模块调用不同功能模块的 py 文件）：
    ① 数据与特征       → morf_digital_trade.py
    ② 文献计量图表     → make_figures.py
    ③ 滚动预测实验     → morf_digital_trade.py
    ④ 变量重要性与消融 → morf_digital_trade.py
    ⑤ 说明与版本       → —
    ⑥ 2026—2027 年度预测 → forecast_long.py
"""

import os
import sys
import math
from datetime import date

import matplotlib

matplotlib.use("Agg")          # 无界面后端，必须在导入功能模块之前设置

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import morf_digital_trade as mdt      # 功能模块一：算法与实验
import make_figures as mfig           # 功能模块二：文献计量图
import forecast_long as flg           # 功能模块三：长期预测与年度回测

# ------------------------------------------------------------------ 版本信息
VERSION = "v1.2.0"
BUILD_DATE = "2026-12-10"
AUTHOR = "24001077 林子逸"

st.set_page_config(
    page_title="数字贸易多指标预测 · 算法演示",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ 全局样式
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 3.5rem;}
      h1, h2, h3 {letter-spacing: .5px;}
      .meta-card {
        background: #f6f8fa; border: 1px solid #e3e8ee; border-radius: 10px;
        padding: 12px 16px; font-size: 13px; color: #4a5568; line-height: 1.7;
      }
      .footer-fixed {
        position: fixed; left: 0.9rem; bottom: 0.6rem; z-index: 9999;
        font-size: 11.5px; color: #8b95a1; line-height: 1.55;
        background: rgba(255,255,255,.86); padding: 6px 10px; border-radius: 8px;
        border: 1px solid #eceff3;
      }
      section[data-testid="stSidebar"] {padding-bottom: 90px;}
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Microsoft YaHei, SimHei, sans-serif", size=12),
    margin=dict(l=60, r=24, t=56, b=52),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)

C_MAIN, C_ALT, C_ACC, C_WARN = "#1f4e79", "#2e8b57", "#c0504d", "#8c8c8c"


# ------------------------------------------------------------------ 缓存计算
@st.cache_data(show_spinner=False)
def get_panel(periods: int, seed: int) -> pd.DataFrame:
    return mdt.simulate_panel(periods=periods, seed=seed)


@st.cache_data(show_spinner=False)
def run_rolling(periods, seed, horizons, n_origins, mode, models, params_key, force=False):
    # 默认参数 + 论文口径时，优先读取随程序提交的预计算结果，避免云端重复计算
    if (not force and tuple(horizons) == (1, 3, 6) and int(n_origins) == 12 and mode == "growth"
            and set(models) == {"MORF", "RF-Indep", "GBDT", "VAR1", "RW"}
            and dict(params_key) == PRE_COMPUTED_KEY):
        res = _load_precomputed()
        if res is not None:
            err_h, err_i = mdt.aggregate(res)
            return res, err_h, err_i

    df = mdt.simulate_panel(periods=periods, seed=seed)
    res = mdt.rolling_evaluation(
        df, horizons=tuple(horizons), n_origins=int(n_origins), mode=mode,
        models=tuple(models), forest_params=dict(params_key), seed=int(seed),
    )
    err_h, err_i = mdt.aggregate(res)
    return res, err_h, err_i


PRE_COMPUTED_KEY = {"n_estimators": 120, "max_depth": 7, "min_samples_leaf": 3,
                    "max_features": 0.6, "n_thresholds": 32}


def _load_precomputed():
    p = os.path.join(BASE_DIR, "results", "rolling_predictions.csv")
    if not os.path.exists(p):
        return None
    try:
        res = pd.read_csv(p)
        res["date"] = pd.to_datetime(res["date"])
        return res
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def fit_importance(periods, seed, h, params_key):
    df = mdt.simulate_panel(periods=periods, seed=seed)
    X = df[mdt.CODES].to_numpy(dtype=float)
    F, origins, fnames = mdt.build_features(X, mode="growth")
    keep = origins + h <= len(X) - 1
    Y = mdt.make_target(np.log(X), origins[keep], h)
    model = mdt.MultiOutputRandomForest(random_state=int(seed), **dict(params_key)).fit(F[keep], Y)
    imp = pd.Series(model.importances_, index=fnames).sort_values(ascending=False)
    return imp


@st.cache_data(show_spinner=False)
def ensure_figs():
    """调用 make_figures.py 生成四张文献计量图，返回路径字典"""
    return {
        "concept": mfig.fig_concept_map(),
        "prisma": mfig.fig_prisma(),
        "dist": mfig.fig_distribution(),
        "heat": mfig.fig_heatmap(),
    }


# ------------------------------------------------------------------ 侧边栏
st.sidebar.markdown("### 📈 数字贸易多指标预测")
st.sidebar.caption("多输出随机森林（MORF）· 交互式演示系统")

MODULES = [
    "① 数据与特征工程",
    "② 文献计量图表",
    "③ 滚动预测实验",
    "④ 变量重要性与消融",
    "⑤ 说明与版本",
    "⑥ 2026—2027 年度预测",
]
module = st.sidebar.radio("功能模块", MODULES, index=2)
st.sidebar.divider()

# 数据与森林参数的默认值 = 论文第 5 章的正式设定
DEFAULT = dict(periods=96, seed=20261208, n_estimators=120, max_depth=7,
               min_samples_leaf=3, max_features=0.6, n_thresholds=32,
               n_origins=12, horizons=[1, 3, 6])

periods = DEFAULT["periods"]
seed = DEFAULT["seed"]
forest = dict(n_estimators=DEFAULT["n_estimators"], max_depth=DEFAULT["max_depth"],
              min_samples_leaf=DEFAULT["min_samples_leaf"],
              max_features=DEFAULT["max_features"],
              n_thresholds=DEFAULT["n_thresholds"])
horizons = tuple(DEFAULT["horizons"])
n_origins = DEFAULT["n_origins"]
models = ("MORF", "RF-Indep", "GBDT", "VAR1", "RW")
mode = "growth"
lam12, anchor_k, season_years = 0.54, flg.ANCHOR_K, flg.SEASON_YEARS
lam_scale, lam_floor = flg.LAM_SCALE, 0.20

if module == "① 数据与特征工程":
    st.sidebar.markdown("**数据参数**  ·  调用 `morf_digital_trade.py`")
    periods = st.sidebar.slider("面板期数（月）", 60, 120, DEFAULT["periods"], 6)
    seed = st.sidebar.number_input("随机种子", 1, 99999999, DEFAULT["seed"], 1)
    st.sidebar.caption("默认 96 期（2018-01—2025-12），与论文一致")

elif module in ("③ 滚动预测实验", "④ 变量重要性与消融"):
    forest["n_estimators"] = st.sidebar.slider("树的数量 B", 20, 300, DEFAULT["n_estimators"], 10)
    forest["max_depth"] = st.sidebar.slider("最大深度", 3, 12, DEFAULT["max_depth"], 1)

    if module == "③ 滚动预测实验":
        st.sidebar.markdown("**评估设置**")
        horizons = tuple(st.sidebar.multiselect("预测步长 h（月）", [1, 3, 6, 9, 12], DEFAULT["horizons"])) or (1,)
        models = tuple(st.sidebar.multiselect(
            "对照模型", ["MORF", "RF-Indep", "GBDT", "VAR1", "RW"],
            ["MORF", "RF-Indep", "GBDT", "VAR1", "RW"],
            format_func=lambda k: mdt.MODEL_LABEL[k])) or ("MORF",)
        mode = st.sidebar.radio("建模对象", ["growth", "level"],
                                format_func=lambda v: "对数增长率（推荐）" if v == "growth" else "水平值（消融对照）",
                                horizontal=True)

    with st.sidebar.expander("高级参数（一般不用动）"):
        forest["min_samples_leaf"] = st.slider("叶节点最小样本", 1, 10, DEFAULT["min_samples_leaf"], 1)
        forest["max_features"] = st.slider("特征子集比例", 0.2, 1.0, DEFAULT["max_features"], 0.1)
        forest["n_thresholds"] = st.slider("候选分裂阈值数", 4, 64, DEFAULT["n_thresholds"], 4)
        if module == "③ 滚动预测实验":
            n_origins = st.slider("滚动起点个数", 4, 20, DEFAULT["n_origins"], 1)
        st.caption("改动任一参数都会触发重算（约 2—3 分钟）。")

elif module == "⑥ 2026—2027 年度预测":
    st.sidebar.markdown("**长期预测选项** ·  调用 `forecast_long.py`")
    lam12 = st.sidebar.slider(
        "12 步收缩系数 λ₁₂", 0.30, 0.90, 0.54, 0.02,
        help="越大越信模型自己的判断；越小越把“一年后”的预测拉回历史平均增速。"
             "1.00 = 完全信模型，0.30 = 基本按历史趋势走")
    anchor_k = st.sidebar.slider(
        "基准窗口（月）", 1, 6, flg.ANCHOR_K, 1,
        help="用最近几个月的“去季节”均值作为整条路径的基准；取 1 即直接用当月起算")
    season_years = st.sidebar.slider(
        "季节形状窗口（年）", 3, 8, flg.SEASON_YEARS, 1,
        help="用最近几年估计月度季节形状，再据此把全年锚点分配到十二个月")
    lam_scale = -11.0 / math.log(lam12) if lam12 < 1 else 99.0
    st.sidebar.caption("三项都是后处理参数：改动后秒级重算，不重新训练模型。"
                       "回测指标与预测路径会同步变化，便于做敏感性分析。")

recalc = st.sidebar.button("🔄 修改后重新计算", width="stretch", type="primary")
if recalc:
    st.session_state["force_recompute"] = True
    st.cache_data.clear()
    st.toast("已清除缓存，将按当前参数重新计算", icon="✅")
force_recompute = bool(st.session_state.get("force_recompute", False))

st.sidebar.divider()
if module == "① 数据与特征工程":
    st.sidebar.info("参数改动后页面会自动重算。")
elif module in ("③ 滚动预测实验", "④ 变量重要性与消融"):
    st.sidebar.caption("默认参数直接读取随程序提交的预计算结果，秒开；改动任一超参或点击上方按钮"
                       "才会真正重跑（约 2—3 分钟）。课堂演示可把 B 调到 60、阈值调到 16 加速。")

# 左下角版本信息
st.sidebar.markdown(
    f"""<div class="footer-fixed">
    版本 {VERSION}<br>日期 {BUILD_DATE}<br>作者 {AUTHOR}
    </div>""",
    unsafe_allow_html=True,
)

params_key = tuple(sorted(forest.items()))


# ================================================================== ① 数据与特征
def page_data():
    st.title("① 数据与特征工程")
    st.caption("调用模块：`morf_digital_trade.py` → `simulate_panel()` / `build_features()`")

    df = get_panel(periods, seed)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("面板规模", f"{df.shape[0]} 期 × {df.shape[1]} 指标")
    c2.metric("时间区间", f"{df.index[0]:%Y-%m}", f"至 {df.index[-1]:%Y-%m}")
    c3.metric("特征维数", "32", "滞后增长率+滚动统计+季节编码")
    c4.metric("数据性质", "校准模拟", "可替换真实 CSV")

    tab1, tab2, tab3 = st.tabs(["指标走势（交互）", "增长与季节结构", "数据预览 / 导出"])

    with tab1:
        norm = st.toggle("归一化到基期=100（便于横向比较）", value=True)
        d = df.copy()
        if norm:
            d = d / d.iloc[0] * 100
        fig = go.Figure()
        palette = [C_MAIN, C_ALT, C_ACC, "#8064a2", "#e08b3c", "#4bacc6"]
        for j, code in enumerate(mdt.CODES):
            fig.add_trace(go.Scatter(x=d.index, y=d[code], name=mdt.NAMES[j],
                                     mode="lines", line=dict(width=2.0, color=palette[j])))
        fig.update_layout(title="六个数字贸易指标的月度走势", yaxis_title="指数（基期=100）" if norm else "原值",
                          **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

        pick = st.selectbox("单指标细看", mdt.CODES, format_func=lambda c: mdt.NAMES[mdt.CODES.index(c)])
        j = mdt.CODES.index(pick)
        s = df[pick]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=s.index, y=s.values, name="水平值", line=dict(color=C_MAIN, width=2)))
        fig2.add_trace(go.Scatter(x=s.index, y=s.pct_change(12) * 100, name="同比增长率(%)",
                                  yaxis="y2", line=dict(color=C_ACC, width=1.4, dash="dot")))
        fig2.update_layout(title=f"{mdt.NAMES[j]}：水平值与同比增速",
                           yaxis=dict(title=f"{mdt.UNITS[j]}"),
                           yaxis2=dict(title="同比 %", overlaying="y", side="right", showgrid=False),
                           **PLOT_LAYOUT)
        st.plotly_chart(fig2, width="stretch")

    with tab2:
        g = np.log(df).diff().dropna() * 100
        m = pd.DataFrame({"month": g.index.month, "g": g.mean(axis=1)})
        figm = go.Figure()
        for mm in range(1, 13):
            figm.add_trace(go.Box(y=m.loc[m.month == mm, "g"], name=f"{mm}月",
                                  marker_color=C_MAIN, boxpoints=False, line=dict(width=1.2)))
        figm.update_layout(title="月度平均对数增长率的季节分布（%）", showlegend=False,
                           yaxis_title="月均对数增长率 %", **PLOT_LAYOUT)
        st.plotly_chart(figm, width="stretch")
        st.caption("11—12 月冲高、2 月回落，是数字贸易指标共同的季节形态；这也是论文中"
                   "sin/cos 月份编码贡献度高达 0.44 的原因。")

    with tab3:
        st.dataframe(df.tail(12).style.format("{:.2f}"), width="stretch")
        st.download_button("⬇ 下载完整面板 CSV（可替换为真实数据）",
                           df.to_csv(encoding="utf-8-sig").encode("utf-8-sig"),
                           file_name="panel_simulated.csv", mime="text/csv")


# ================================================================== ② 文献计量
def page_lit():
    st.title("② 文献计量图表")
    st.caption("调用模块：`make_figures.py` → `fig_concept_map()` / `fig_prisma()` / `fig_distribution()` / `fig_heatmap()`")

    with st.spinner("正在调用 make_figures.py 生成图表…"):
        paths = ensure_figs()

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**图1 文献筛选 PRISMA 流程**")
        st.image(paths["prisma"], width="stretch")
    with c2:
        st.markdown("**图2 五层概念模型**")
        st.image(paths["concept"], width="stretch")

    st.divider()
    years = ["2022", "2023", "2024", "2025", "2026"]
    methods = ["统计时序模型", "树集成模型", "深度时序模型", "图/知识图谱", "因果与可解释ML"]
    M = np.array([[3, 2, 1, 0, 0], [3, 3, 2, 1, 0], [1, 5, 4, 1, 2],
                  [1, 4, 4, 2, 3], [1, 0, 1, 1, 2]])

    c3, c4 = st.columns([1, 1])
    with c3:
        figd = go.Figure()
        for j, mname in enumerate(methods):
            figd.add_trace(go.Bar(x=years, y=M[:, j], name=mname))
        figd.update_layout(barmode="stack", title="纳入文献的年度分布与方法构成（n=47）",
                           yaxis_title="文献数量（篇）", **PLOT_LAYOUT)
        st.plotly_chart(figd, width="stretch")
    with c4:
        methods_s = ["统计时序", "树集成", "深度时序", "图/知识图谱", "因果与可解释"]
        domains = ["贸易规模预测", "跨境电商需求", "数字服务贸易", "贸易网络与潜力", "政策效应评估", "风险与合规"]
        Hm = np.array([[6, 2, 1, 0, 0, 0], [4, 5, 1, 2, 1, 1], [2, 4, 3, 2, 1, 0],
                       [0, 0, 0, 3, 1, 1], [0, 0, 2, 1, 3, 1]])
        figh = go.Figure(go.Heatmap(z=Hm, x=domains, y=methods_s, colorscale="Blues",
                                    text=np.where(Hm > 0, Hm, "—"), texttemplate="%{text}",
                                    textfont=dict(size=12), showscale=True,
                                    colorbar=dict(title="文献数")))
        figh.update_layout(title="研究方法 × 应用领域的交叉分布", **PLOT_LAYOUT)
        st.plotly_chart(figh, width="stretch")

    if st.button("🔁 重新调用 make_figures.py 生成插图文件"):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"四张插图同时写入 `{os.path.join(BASE_DIR, 'figures')}`，可直接用于论文排版。")


# ================================================================== ③ 滚动预测
def page_forecast():
    st.title("③ 滚动预测实验")
    st.caption("调用模块：`morf_digital_trade.py` → `rolling_evaluation()` / `aggregate()`")

    with st.spinner("正在按当前参数做滚动起点样本外评估（约 2—3 分钟，纯 NumPy 实现，结果自动缓存）…"):
        res, err_h, err_i = run_rolling(periods, seed, horizons, n_origins,
                                        mode, models, params_key, force_recompute)
    if force_recompute:  # 一次性生效，避免之后每次交互都强制重算
        st.session_state["force_recompute"] = False

    base_row = err_h[err_h.model == "RW"].set_index("horizon")["MAPE_mean"] if "RW" in models else None
    if res is None or len(res) == 0 or len(err_h) == 0:
        st.error("当前参数组合下没有产生任何样本外预测结果。请减少“预测步长”、增加“滚动起点个数”，"
                 "或恢复默认参数后重试。")
        return
    cols = st.columns(len(horizons) + 1)
    for k, h in enumerate(horizons):
        v = err_h[(err_h.model == "MORF") & (err_h.horizon == h)]
        if len(v) == 0:
            continue
        val = float(v.MAPE_mean.iloc[0])
        delta = None
        if base_row is not None and h in base_row.index:
            delta = f"较随机游走 {(val / float(base_row[h]) - 1) * 100:+.1f}%"
        cols[k].metric(f"MORF · h={h} 月", f"{val:.2f}%", delta, delta_color="inverse")
    cols[-1].metric("建模对象", "对数增长率" if mode == "growth" else "水平值",
                    f"B={forest['n_estimators']} / 深度{forest['max_depth']}")

    tab1, tab2, tab3 = st.tabs(["预测值 vs 实际值", "误差结构", "明细表"])

    with tab1:
        cc1, cc2 = st.columns([1, 3])
        h_sel = cc1.selectbox("预测步长 h", horizons, index=0)
        code = cc2.selectbox("指标", mdt.CODES, index=0,
                             format_func=lambda c: mdt.NAMES[mdt.CODES.index(c)])
        g = res[res.horizon == h_sel]
        fig = go.Figure()
        d0 = g[g.model == "MORF"].sort_values("date")
        fig.add_trace(go.Scatter(x=d0["date"], y=d0[f"true_{code}"], name="实际值",
                                 mode="lines+markers", line=dict(color="black", width=2.6),
                                 marker=dict(size=5)))
        for m in [x for x in ["MORF", "GBDT", "VAR1", "RW", "RF-Indep"] if x in g.model.unique()]:
            dm = g[g.model == m].sort_values("date")
            fig.add_trace(go.Scatter(x=dm["date"], y=dm[code], name=mdt.MODEL_LABEL[m],
                                     mode="lines",
                                     line=dict(width=1.5, color=mdt.MODEL_COLOR[m],
                                               dash="dot" if m == "RW" else "solid")))
        fig.update_layout(title=f"{mdt.NAMES[mdt.CODES.index(code)]}：{h_sel} 步向前样本外预测",
                          yaxis_title=f"{mdt.UNITS[mdt.CODES.index(code)]}", **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

        err_pct = []
        for m in g.model.unique():
            dm = g[g.model == m].sort_values("date")
            err_pct.append(go.Bar(name=mdt.MODEL_LABEL[m], x=dm["date"],
                                  y=(dm[code] - dm[f"true_{code}"]) / dm[f"true_{code}"] * 100,
                                  marker_color=mdt.MODEL_COLOR[m]))
        figb = go.Figure(err_pct)
        figb.update_layout(barmode="group", title="逐期相对误差（%）", yaxis_title="%", **PLOT_LAYOUT)
        st.plotly_chart(figb, width="stretch")

    with tab2:
        fige = go.Figure()
        for m in [x for x in ["MORF", "RF-Indep", "GBDT", "VAR1", "RW"] if x in err_h.model.unique()]:
            d = err_h[err_h.model == m].sort_values("horizon")
            fige.add_trace(go.Scatter(x=d["horizon"], y=d["MAPE_mean"], name=mdt.MODEL_LABEL[m],
                                      mode="lines+markers",
                                      line=dict(color=mdt.MODEL_COLOR[m], width=2.2),
                                      marker=dict(size=8)))
        fige.update_layout(title="跨指标平均 MAPE 随预测步长的变化", xaxis_title="步长 h（月）",
                           yaxis_title="MAPE（%）", **PLOT_LAYOUT)
        st.plotly_chart(fige, width="stretch")

        h_sel2 = st.selectbox("指标级误差（MAPE, %）", horizons, index=len(horizons) - 1, key="h2")
        sub = err_i[err_i.horizon == h_sel2]
        if len(sub) == 0:
            st.info(f"h={h_sel2} 在该参数组合下缺少指标级误差记录（可能是起点不足），已跳过该热力图。")
        else:
            piv = sub.pivot(index="model", columns="indicator", values="MAPE")
            piv = piv.reindex([x for x in ["MORF", "RF-Indep", "GBDT", "VAR1", "RW"] if x in piv.index])
            if piv.empty or piv.shape[0] == 0 or piv.shape[1] == 0:
                st.info("指标级误差矩阵为空，已跳过该热力图。")
            else:
                piv = piv.fillna(np.nan)
                figp = go.Figure(go.Heatmap(z=piv.values, x=list(piv.columns),
                                            y=[mdt.MODEL_LABEL[i] for i in piv.index],
                                            colorscale="RdYlGn_r", text=np.round(piv.values, 2),
                                            texttemplate="%{text}", colorbar=dict(title="MAPE %")))
                figp.update_layout(title=f"各指标误差分解（h={h_sel2}）", **PLOT_LAYOUT)
                st.plotly_chart(figp, width="stretch")

    with tab3:
        show = err_h.copy()
        show["模型"] = show.model.map(mdt.MODEL_LABEL)
        st.markdown("**模型 × 步长的误差汇总**")
        st.dataframe(show[["模型", "horizon", "MAPE_mean", "MAE_mean", "RMSE_mean", "nMAE_mean"]]
                     .rename(columns={"horizon": "步长h", "MAPE_mean": "MAPE(%)",
                                      "MAE_mean": "MAE", "RMSE_mean": "RMSE", "nMAE_mean": "nMAE(%)"})
                     .style.format({"MAPE(%)": "{:.2f}", "MAE": "{:.2f}",
                                    "RMSE": "{:.2f}", "nMAE(%)": "{:.2f}"}),
                     width="stretch")
        st.download_button("⬇ 下载逐起点预测明细 CSV",
                           res.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                           file_name="rolling_predictions.csv", mime="text/csv")


# ================================================================== ④ 重要性与消融
def page_importance():
    st.title("④ 变量重要性与建模对象消融")
    st.caption("调用模块：`morf_digital_trade.py` → `build_features()` / `MultiOutputRandomForest.importances_`")

    h_imp = st.select_slider("变量重要性所基于的预测步长 h", options=[1, 3, 6], value=3)
    imp = fit_importance(periods, seed, h_imp, params_key)
    top = imp.head(12)[::-1]

    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                           marker=dict(color=top.values, colorscale="Blues", showscale=False),
                           text=np.round(top.values, 3), textposition="outside"))
    fig.update_layout(title=f"多输出随机森林变量重要性（Top 12，h={h_imp}）",
                      xaxis_title="归一化不纯度减少量", height=520, **PLOT_LAYOUT)
    st.plotly_chart(fig, width="stretch")
    st.caption("月份余弦编码（cos_m）贡献度最高，其次是二阶滞后增长率——与论文 5.5.4 节结论一致："
               "数字贸易指标呈“强季节、短记忆”特征。")

    st.divider()
    st.markdown("**消融实验：建模对象用对数增长率还是水平值？**")
    st.caption("树模型的预测值只能落在训练样本取值范围内，无法外推到未见过的水平值，"
               "因此对强趋势序列必须做平稳化处理。下面用同一算法、同一评估协议只改建模对象。")
    if st.button("▶ 运行消融对比（约 40—90 秒）"):
        with st.spinner("正在分别以增长率与水平值建模…"):
            _, err_g, _ = run_rolling(periods, seed, (1, 3, 6), n_origins, "growth", ("MORF",), params_key)
            _, err_l, _ = run_rolling(periods, seed, (1, 3, 6), n_origins, "level", ("MORF",), params_key)
        tab = pd.DataFrame({
            "步长h": err_g.horizon,
            "增长率建模 MAPE(%)": err_g.MAPE_mean.round(2).values,
            "水平值建模 MAPE(%)": err_l.MAPE_mean.round(2).values,
        })
        tab["相对改善(%)"] = ((1 - tab.iloc[:, 1] / tab.iloc[:, 2]) * 100).round(1)

        figab = go.Figure()
        figab.add_trace(go.Bar(x=tab["步长h"], y=tab["增长率建模 MAPE(%)"], name="增长率（本文）",
                               marker_color=C_MAIN, text=tab["增长率建模 MAPE(%)"], textposition="outside"))
        figab.add_trace(go.Bar(x=tab["步长h"], y=tab["水平值建模 MAPE(%)"], name="水平值（对照）",
                               marker_color=C_WARN, text=tab["水平值建模 MAPE(%)"], textposition="outside"))
        figab.update_layout(barmode="group", title="建模对象消融：跨指标平均 MAPE",
                            xaxis_title="步长 h（月）", yaxis_title="MAPE（%）", **PLOT_LAYOUT)
        st.plotly_chart(figab, width="stretch")
        st.dataframe(tab, width="stretch", hide_index=True)


# ================================================================== ⑥ 长期预测
@st.cache_data(show_spinner=False)
def load_raws_cached():
    """读取 fit_raw() 保存的四个起点原始输出（很小，秒开）"""
    return flg.load_raws()


def _plot_forecast(dfp, fc, code):
    hist = dfp[code].iloc[-37:]
    f = fc[fc.code == code].sort_values("date")
    base_x, base_y = dfp.index[-1], float(dfp[code].iloc[-1])
    xs = [base_x] + list(f["date"])
    ys = [base_y] + list(f["pred"])
    lo = [base_y] + list(f["lo"])
    hi = [base_y] + list(f["hi"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="历史实际",
                             mode="lines", line=dict(color="#222222", width=2.4)))
    fig.add_trace(go.Scatter(x=xs, y=hi, line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=lo, name="10%—90% 区间", fill="tonexty",
                             fillcolor="rgba(31,78,121,0.16)", line=dict(width=0),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, name="预测（2026—2027）",
                             mode="lines+markers", marker=dict(size=4),
                             line=dict(color=C_MAIN, width=2.6)))
    fig.add_vline(x=str(dfp.index[-1].date()), line=dict(color=C_ACC, width=1, dash="dash"))
    j = mdt.CODES.index(code)
    fig.update_layout(title=f"{mdt.NAMES[j]}：历史 + 预测（起点 2025-12）",
                      yaxis_title=mdt.UNITS[j], height=430, **PLOT_LAYOUT)
    return fig


def _plot_backtest(bt, code):
    g = bt[bt.code == code]
    colors = {2023: "#8c8c8c", 2024: "#2e8b57", 2025: "#1f4e79"}
    fig = go.Figure()
    for y, gy in g.groupby("year"):
        gy = gy.sort_values("h")
        fig.add_trace(go.Scatter(x=gy.h, y=gy.true, name=f"{y} 实际", mode="lines",
                                 line=dict(color=colors[y], width=2.4)))
        fig.add_trace(go.Scatter(x=gy.h, y=gy.pred, name=f"{y} 预测", mode="lines+markers",
                                 marker=dict(size=5),
                                 line=dict(color=colors[y], width=1.4, dash="dot")))
    j = mdt.CODES.index(code)
    fig.update_layout(title=f"{mdt.NAMES[j]}：三个年度的整年回测（实线=实际，点线=预测）",
                      xaxis_title="预测步长（月）", yaxis_title=mdt.UNITS[j],
                      xaxis=dict(tickmode="linear", tick0=1, dtick=1), height=430, **PLOT_LAYOUT)
    return fig


def page_long():
    st.title("⑥ 2026—2027 年度预测与年度回测")
    st.caption("调用模块：`forecast_long.py` → `fit_raw()` / `reconstruct()`"
               "（模型只训练一次并存盘，页面左侧的选项都只做后处理，秒级重算）")

    raws = load_raws_cached()
    if raws is None:
        st.warning("尚未生成原始输出。点下方按钮训练一次（约 2 分钟），之后所有选项都是秒级。")
        if st.button("▶ 训练并保存（约 2 分钟）", type="primary"):
            with st.spinner("正在训练多步模型（24 步 + 三年回测）…"):
                flg.export_raw(flg.simulate_panel(96, flg.SEED))
            st.cache_data.clear()
            st.rerun()
        return

    dfp = get_panel(periods, seed)
    R = flg.rebuild_all(dfp, raws, lam_floor, anchor_k, season_years, lam_scale)
    fc, bt, bm, summ = R["fc"], R["bt"], R["bm"], R["summary"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("整年月度误差", f"{bm.MAPE.mean():.2f}%", "三年 × 六指标")
    c2.metric("年度合计误差", f"{bm.annual_err.abs().mean():.2f}%", "年度口径")
    c3.metric("月度方向命中", f"{bm.dir_hit.mean():.1f}%", "涨跌判断")
    c4.metric("当前选项", f"λ₁₂ = {lam12:.2f}", f"基准 {anchor_k} 月 / 季节 {season_years} 年")

    st.caption("左侧三个滑块是后处理选项：改完预测路径、区间，以及上面三个回测指标会同时更新——"
               "回测与预测用的是同一套构造方式，口径一致。")

    t1, t2, t3 = st.tabs(["2027 年 12 个月", "年度回测", "年度汇总与下载"])

    with t1:
        y = st.radio("年份", [2027, 2026], horizontal=True, key="ly")
        sub = fc[fc.date.dt.year == y]
        piv = sub.pivot(index="date", columns="name", values="pred")
        piv.index = [f"{d.month} 月" for d in piv.index]
        deti_name = mdt.NAMES[mdt.CODES.index("deti")]
        tot = piv.sum()
        tot[deti_name] = piv[deti_name].mean()
        piv2 = pd.concat([piv, pd.DataFrame([tot], index=["全年合计（指数为年均）"])])
        SHORT = {"跨境电商进出口额": "跨境电商", "数字服务贸易额": "数字服务",
                 "可数字化交付服务出口额": "数字化交付出口", "数字订购贸易进口额": "数字订购进口",
                 "跨境电子支付结算额": "跨境支付", "数字贸易发展指数": "发展指数"}
        piv2 = piv2.rename(columns=SHORT)
        st.markdown(f"**{y} 年逐月预测值**（调整左侧选项，下表与下图立即更新）")
        st.dataframe(piv2.style.format("{:,.1f}"), width="stretch")
        st.caption("金额类指标为当月值，末行为全年合计；发展指数末行为年均值（指数求和无意义）。"
                   "单位：亿元 / 亿美元 / 点（发展指数）。")

        code = st.selectbox("看图指标", mdt.CODES, index=0, key="lc",
                            format_func=lambda c: mdt.NAMES[mdt.CODES.index(c)])
        st.plotly_chart(_plot_forecast(dfp, fc, code), width="stretch")

    with t2:
        st.markdown(
            "把 2022-12、2023-12、2024-12 当成“当时不知道未来”的起点，**只用起点及以前的数据**训练，"
            "一次性预测接下来 12 个月，再与实际值比对。三年都没有参与训练，是真正的样本外检验。"
        )
        code2 = st.selectbox("看图指标", mdt.CODES, index=0, key="bc",
                             format_func=lambda c: mdt.NAMES[mdt.CODES.index(c)])
        st.plotly_chart(_plot_backtest(bt, code2), width="stretch")

        st.markdown("**分指标误差 MAPE（%，越小越好）**")
        pv = bm.pivot(index="name", columns="year", values="MAPE").round(2)
        pv["三年均值"] = pv.mean(axis=1).round(2)
        pv = pv.reset_index().rename(columns={"name": "指标", 2023: "2023年",
                                              2024: "2024年", 2025: "2025年"})
        st.dataframe(pv, width="stretch", hide_index=True)
        st.caption("指数类指标年增速仅约 2%，月度信噪比最低，相对误差天然偏高；"
                   "其余五个金额类指标整年平均误差在 2%—6%。")

    with t3:
        y3 = st.radio("目标年份", [2027, 2026], horizontal=True, key="sy")
        cols = ["name", "unit", "口径", "2025实际", f"{y3}预测", f"{y3}同比%",
                f"{y3}区间下", f"{y3}区间上"]
        show = summ[cols].copy()
        fmt = {c: "{:,.1f}" for c in cols[3:] if c != f"{y3}同比%"}
        fmt[f"{y3}同比%"] = "{:+.1f}%"
        st.dataframe(show.style.format(fmt), width="stretch", hide_index=True)
        st.caption("区间为 10%—90% 区间，宽度取自上面回测中同一步长的误差分布，不依赖正态假设。")

        out = fc[["date", "code", "name", "unit", "h", "pred", "lo", "hi"]].copy()
        st.download_button("⬇ 下载当前选项下的 24 个月预测 CSV",
                           out.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                           file_name="forecast_2026_2027.csv", mime="text/csv")


# ================================================================== ⑤ 说明
def page_about():
    st.title("⑤ 说明与版本")
    st.markdown(
        f"""
        <div class="meta-card">
        <b>系统名称</b>：数字贸易多指标预测 · 交互式算法演示<br>
        <b>版本号</b>：{VERSION}　　<b>构建日期</b>：{BUILD_DATE}　　<b>作者</b>：{AUTHOR}<br>
        <b>运行环境</b>：Python 3.13 · Streamlit · NumPy · scikit-learn · Plotly · Matplotlib
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### 一、文件构成（功能函数与界面分离）")
    st.code(
        "app.py                 界面交互层：只负责布局、参数与图表编排\n"
        "morf_digital_trade.py  功能模块一：数据生成、特征构造、多输出随机森林、基准模型、滚动评估\n"
        "make_figures.py        功能模块二：概念模型图、PRISMA 流程、年度分布、方法—领域热力图\n"
        "forecast_long.py       功能模块三：24 步长期外推、年度回测、区间与年度汇总\n"
        "figures/               图片输出目录（界面与论文共用同一批插图）\n"
        "results/               面板数据、预测明细、误差汇总",
        language="text",
    )
    st.markdown("#### 二、模块调用关系")
    st.table(pd.DataFrame({
        "界面模块": ["① 数据与特征", "② 文献计量图表", "③ 滚动预测实验", "④ 重要性与消融", "⑥ 年度预测"],
        "调用的 py 文件": ["morf_digital_trade.py", "make_figures.py",
                          "morf_digital_trade.py", "morf_digital_trade.py", "forecast_long.py"],
        "调用的函数": ["simulate_panel / build_features",
                     "fig_concept_map / fig_prisma / fig_distribution / fig_heatmap",
                     "rolling_evaluation / aggregate",
                     "build_features / MultiOutputRandomForest",
                     "annual_backtest / annual_forecast / annual_summary"],
    }))
    st.markdown("#### 三、参数说明")
    st.table(pd.DataFrame({
        "参数": ["树的数量 B", "最大深度", "叶节点最小样本", "特征子集比例", "候选分裂阈值数", "预测步长 h", "滚动起点数"],
        "默认值（论文设定）": ["120", "7", "3", "0.6", "32", "1 / 3 / 6", "12"],
        "作用": ["森林规模，越大越稳但越慢", "控制单树复杂度，小样本下 7 层已接近上限",
               "抑制过拟合，样本量约 80 时取 3", "每次分裂随机抽取的特征比例",
               "候选切分点个数，32 是精度与耗时的折中", "预测 1、3、6 个月后的水平值",
               "滚动起点个数，用于样本外评估"],
    }))
    st.markdown("#### 四、与论文的对应关系")
    st.markdown(
        "- 第 4 章文献分析中的图 1—图 4 由 `make_figures.py` 生成，模块 ② 可一键复现；\n"
        "- 第 5 章算法实现与全部数值结果由 `morf_digital_trade.py` 复现，模块 ③④ 可改参数重算；\n"
        "- 论文表 8—表 11 的数值对应本系统默认参数下的输出。\n\n"
        "> 提示：实验数据为按公开年度统计量级校准的模拟面板，仅用于方法验证；"
        "论文 5.4、5.6 节已作说明，`load_panel()` 支持无缝替换为真实 CSV。"
    )


PAGES = {
    "① 数据与特征工程": page_data,
    "② 文献计量图表": page_lit,
    "③ 滚动预测实验": page_forecast,
    "④ 变量重要性与消融": page_importance,
    "⑤ 说明与版本": page_about,
    "⑥ 2026—2027 年度预测": page_long,
}
try:
    PAGES[module]()
except Exception as exc:  # 兜底：任何一个模块出错都不让整页崩成红色堆栈
    st.error(f"模块「{module}」运行出错：{type(exc).__name__}: {exc}")
    st.caption("常见原因：参数组合过激进（例如步长 12 个月只留 4 个滚动起点）导致样本外样本不足。"
               "点侧边栏“🔄 修改后重新计算”、或把参数调回默认值后再试。")
    with st.expander("查看详细堆栈（排查用）"):
        st.exception(exc)