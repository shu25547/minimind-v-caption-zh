import json, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
root = sys.argv[1]; out = sys.argv[2]
fp = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(fp); plt.rcParams["font.family"] = fm.FontProperties(fname=fp).get_name()
def curve(n):
    h = json.load(open(f"{root}/ckpt/{n}/log_history.json"))
    L = [x for x in h if "loss" in x and "step" in x]
    return [x["step"] for x in L], [x["loss"] for x in L]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
ink2, grid = "#5f5e5a", "#e4e2dc"
for ax in axes:
    ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=9)
x, y = curve("qwen_sft_all")
axes[0].plot(x, y, color="#2a78d6", lw=2)
axes[0].set_title("全量数据 LoRA SFT（r = 16，2 轮）", fontsize=11, loc="left")
axes[0].set_xlabel("训练步数", color=ink2, fontsize=9); axes[0].set_ylabel("训练 loss", color=ink2, fontsize=9)
cols = {"qwen_sft_700_r4": ("#86b6ef", "r = 4（7.5M）"), "qwen_sft_700": ("#2a78d6", "r = 16（29.9M）"), "qwen_sft_700_r64": ("#104281", "r = 64（119.7M）")}
for n, (c, lab) in cols.items():
    x, y = curve(n); axes[1].plot(x, y, color=c, lw=2, marker="o", ms=4, label=lab)
    axes[1].annotate(lab.split("（")[0], (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=ink2)
axes[1].set_title("700 张数据上的 LoRA 秩对比", fontsize=11, loc="left")
axes[1].set_xlabel("训练步数", color=ink2, fontsize=9)
axes[1].legend(frameon=False, fontsize=9); axes[1].set_xlim(right=max(curve("qwen_sft_700")[0]) * 1.12)
fig.tight_layout(); fig.savefig(out, bbox_inches="tight")
