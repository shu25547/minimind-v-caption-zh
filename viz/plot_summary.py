"""画 README 用的总结图：左 = 冻结策略消融，右 = 数据规模曲线。都是测试集 CIDEr-D 和 95% 置信区间。

    python viz/plot_summary.py      # 输出 results/test/summary.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ["Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "SimHei"]:
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

m = json.load(open("results/test/metrics.json", encoding="utf-8"))["systems"]
INK, MUTED, GRID, BAR = "#0b0b0b", "#52514e", "#e6e5e1", "#3b6fb6"


def ci(k):
    c, (lo, hi) = m[k]["CIDEr"], m[k]["CIDEr_ci"]
    return c, c - lo, hi - c


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)

# 左：冻结策略（训练集 700 张）
names = [("cap_f2_700", "仅投影层\n1.2M 参数"), ("cap_f1_700", "投影层 + 首末层\n15.9M 参数"), ("cap_f0_700", "语言模型全参\n65.1M 参数")]
for i, (k, label) in enumerate(names):
    c, lo, hi = ci(k)
    ax1.bar(i, c, width=0.55, color=BAR)
    ax1.errorbar(i, c, yerr=[[lo], [hi]], color=INK, capsize=4, lw=1.2)
    ax1.text(i, c + hi + 0.06, f"{c:.2f}", ha="center", color=INK, fontsize=10)
ax1.set_xticks(range(3), [l for _, l in names], fontsize=9)
ax1.set_title("可训练参数消融（训练集 700 张）", fontsize=11, color=INK, loc="left")

# 右：数据规模（freeze_llm=1）
sizes = [(700, "cap_f1_700"), (2000, "cap_f1_2000"), (5999, "cap_f1_all")]
xs = [s for s, _ in sizes]
cs = [ci(k) for _, k in sizes]
ax2.plot(xs, [c for c, _, _ in cs], color=BAR, lw=2, marker="o", ms=7)
ax2.errorbar(xs, [c for c, _, _ in cs], yerr=[[lo for _, lo, _ in cs], [hi for _, _, hi in cs]],
             fmt="none", ecolor=INK, capsize=4, lw=1.2)
for x, (c, _, hi) in zip(xs, cs):
    ax2.text(x, c + hi + 0.04, f"{c:.2f}", ha="center", color=INK, fontsize=10)
ax2.set_xscale("log")
ax2.set_xticks(xs, ["700", "2000", "5999"])
ax2.minorticks_off()
ax2.set_xlabel("训练图片数（对数坐标）", fontsize=9, color=MUTED)
ax2.set_title("数据规模（投影层 + 首末层）", fontsize=11, color=INK, loc="left")

for ax in (ax1, ax2):
    ax.set_ylim(0, 2.4)
    ax.set_ylabel("测试集 CIDEr-D", fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)

fig.text(0.01, 0.01, "误差线为 1000 张测试图上的 bootstrap 95% 置信区间。未微调的原始权重 CIDEr-D 为 0.00（输出约 70 字的长段描述）。",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("results/test/summary.png")
print("写出 results/test/summary.png")
