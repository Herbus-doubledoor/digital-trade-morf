# -*- coding: utf-8 -*-
"""论文插图：概念模型、PRISMA 流程、文献分布、方法—领域热力图"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 220
plt.rcParams["savefig.bbox"] = "tight"

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)


# ---------------------------------------------------------------- 图1 概念模型
def fig_concept_map():
    fig, ax = plt.subplots(figsize=(10.6, 5.9))
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 100)
    ax.axis("off")

    bands = [
        ("数据层\nData", 2, 21, "#dbe5f1"),
        ("特征层\nFeature", 23, 42, "#e2efda"),
        ("方法层\nMethod", 44, 63, "#fde9d9"),
        ("任务层\nTask", 65, 82, "#e6e0ec"),
        ("价值层\nValue", 84, 103, "#f2f2f2"),
    ]
    for title, x0, x1, color in bands:
        ax.add_patch(Rectangle((x0, 10), x1 - x0, 84, facecolor=color,
                               edgecolor="#8e8e8e", lw=0.6, alpha=0.45))
        ax.text((x0 + x1) / 2, 90.5, title, ha="center", va="center",
                fontsize=8.6, color="#333333", linespacing=1.25)

    items = {
        0: ["海关与平台交易数据", "国际收支(BOP)服务贸易", "数字企业营收/年报", "文本:研报·政策·评论", "物流轨迹与支付流水"],
        1: ["规模与增速特征", "结构与占比特征", "数字基础设施特征", "价格与汇率特征", "预期与情绪特征(NLP)"],
        2: ["统计时序\nARIMA/VAR", "树集成\nRF/GBDT/XGBoost", "深度时序\nLSTM/Transformer", "图与知识图谱\nGNN/KG", "因果与可解释\nDML/SHAP"],
        3: ["多指标联合预测", "拐点与波动识别", "数字贸易政策评估", "贸易潜力与风险预警"],
        4: ["宏观形势监测", "企业选品与库存", "规则谈判支撑"],
    }
    centers = [11.5, 32.5, 53.5, 73.5, 93.5]
    for bi, (title, x0, x1, color) in enumerate(bands):
        ys = np.linspace(80, 18, len(items[bi]))
        for y, txt in zip(ys, items[bi]):
            w = (x1 - x0) - 3.4
            ax.add_patch(FancyBboxPatch((x0 + 1.7, y - 5.4), w, 10.8,
                                        boxstyle="round,pad=0.3,rounding_size=1.6",
                                        facecolor="white", edgecolor="#7f7f7f", lw=0.75))
            ax.text(x0 + 1.7 + w / 2, y, txt, ha="center", va="center",
                    fontsize=7.2, linespacing=1.35)

    # 层间箭头
    for i in range(4):
        x_start, x_end = bands[i][2], bands[i + 1][1]
        for y in (66, 47, 28):
            ax.add_patch(FancyArrowPatch((x_start + 0.4, y), (x_end - 0.4, y),
                                         arrowstyle="-|>", mutation_scale=11,
                                         lw=0.9, color="#595959",
                                         shrinkA=0, shrinkB=0))
    # 反馈回路（置于层带下方，避免穿越节点）
    ax.add_patch(FancyArrowPatch((93.5, 6.6), (11.5, 6.6),
                                 arrowstyle="-|>", mutation_scale=12,
                                 lw=0.9, color="#c00000", linestyle="--"))
    ax.text(52.5, 2.6, "反馈：预测误差归因 → 特征重构与数据补充", ha="center",
            fontsize=7.4, color="#c00000")

    ax.text(53, 97.6, "机器学习在数字贸易领域研究的概念模型", ha="center",
            fontsize=10.5, fontweight="bold")
    p = os.path.join(FIG, "fig1_concept_map.png")
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 图2 PRISMA 流程
def fig_prisma():
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(18, 102)
    ax.axis("off")

    def box(x, y, w, h, text, fc="white", fs=7.6, ec="#4d4d4d"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.4",
                                    facecolor=fc, edgecolor=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.5)

    def arrow(x, y0, y1, label="", lx=0):
        ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                     mutation_scale=12, lw=0.95, color="#404040"))
        if label:
            ax.text(x + 1.2 + lx, (y0 + y1) / 2, label, fontsize=6.8, va="center", color="#404040")

    # 识别
    box(22, 84, 46, 11, "数据库检索识别记录\nCNKI 268 + WoS 154 + Scopus 64 = 486", "#dbe5f1")
    box(72, 84, 25, 11, "去除重复记录\nn = 114", "#f2f2f2", 7.2)
    ax.add_patch(FancyArrowPatch((68, 89.5), (72, 89.5), arrowstyle="-|>", mutation_scale=11,
                                 lw=0.9, color="#404040"))

    # 筛选
    arrow(22, 84, 74, "去重后 n = 372")
    box(10, 63, 44, 11, "标题与摘要筛选\n剔除主题不符、非实证/非方法类 n = 286", "#e2efda")
    arrow(10, 63, 53, "全文评估 n = 86")
    box(10, 42, 44, 11, "全文评估\n剔除无算法细节、数据不可追溯、重复发表 n = 39", "#fde9d9")
    arrow(10, 42, 32, "纳入定性综合 n = 47")
    box(10, 21, 44, 11, "纳入定性综合与主题编码\nn = 47（其中 14 篇深度编码）", "#e6e0ec")

    # 右侧排除说明
    def note(y, t):
        ax.text(58, y, t, fontsize=7.0, va="center", linespacing=1.45, color="#404040")
        ax.plot([55.5, 57], [y, y], lw=0.8, ls=":", color="#808080")

    note(68.5, "排除: 综述/评论 62 篇\n非数字贸易场景 148 篇\n重复与撤稿 76 篇")
    note(47.5, "排除: 无量化结果 21 篇\n仅政策文本分析 18 篇")
    note(26.5, "外文 21 篇 / 中文 26 篇\n2022—2026 年发表 100%")

    ax.text(50, 98.5, "文献筛选的 PRISMA 流程", ha="center", fontsize=10, fontweight="bold")
    p = os.path.join(FIG, "fig2_prisma.png")
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 图3 年度—方法分布
def fig_distribution():
    years = ["2022", "2023", "2024", "2025", "2026"]
    methods = ["统计时序模型", "树集成模型", "深度时序模型", "图/知识图谱", "因果与可解释ML"]
    data = np.array([
        [3, 2, 1, 0, 0],   # 2022
        [3, 3, 2, 1, 0],   # 2023
        [1, 5, 4, 1, 2],   # 2024
        [1, 4, 4, 2, 3],   # 2025
        [1, 0, 1, 1, 2],   # 2026
    ])
    colors = ["#8c8c8c", "#2e8b57", "#1f4e79", "#8064a2", "#c0504d"]

    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    bottom = np.zeros(len(years))
    for j, m in enumerate(methods):
        ax.bar(years, data[:, j], bottom=bottom, label=m, color=colors[j],
               width=0.55, edgecolor="white", lw=0.6)
        bottom += data[:, j]
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 0.25, f"{int(tot)}", ha="center", fontsize=8)
    ax.set_ylabel("文献数量（篇）", fontsize=9)
    ax.set_xlabel("发表年份", fontsize=9)
    ax.set_ylim(0, 17)
    ax.grid(axis="y", alpha=0.2, ls=":")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    ax.set_title("纳入文献的年度分布与研究方法构成（n=47）", fontsize=10)
    fig.tight_layout()
    p = os.path.join(FIG, "fig3_distribution.png")
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 图4 方法—领域热力图
def fig_heatmap():
    methods = ["统计时序", "树集成", "深度时序", "图/知识图谱", "因果与可解释"]
    domains = ["贸易规模\n预测", "跨境电商\n需求", "数字服务\n贸易", "贸易网络\n与潜力", "政策效应\n评估", "风险与\n合规"]
    M = np.array([
        [6, 2, 1, 0, 0, 0],
        [4, 5, 1, 2, 1, 1],
        [2, 4, 3, 2, 1, 0],
        [0, 0, 0, 3, 1, 1],
        [0, 0, 2, 1, 3, 1],
    ], dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=M.max() + 1)
    ax.set_xticks(range(len(domains)))
    ax.set_xticklabels(domains, fontsize=8)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = int(M[i, j])
            ax.text(j, i, v if v else "—", ha="center", va="center", fontsize=8.5,
                    color="white" if v >= 4 else "#333333")
    cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cb.set_label("文献数量（篇）", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_title("研究方法与应用领域的交叉分布（n=47）", fontsize=10)
    ax.set_xlabel("应用领域", fontsize=9, labelpad=6)
    ax.set_ylabel("研究方法", fontsize=9)
    fig.tight_layout()
    p = os.path.join(FIG, "fig4_heatmap.png")
    fig.savefig(p)
    plt.close(fig)
    return p


if __name__ == "__main__":
    for f in (fig_concept_map, fig_prisma, fig_distribution, fig_heatmap):
        print(f())