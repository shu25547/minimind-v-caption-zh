"""
把所有结果做成一个可以直接打开的网页报告 results/report.html（图表 + 表格 + 案例），
面试时打开给面试官看，或者部署到 GitHub Pages。

  python viz/build_report.py --results results --test data/out/test_eval.parquet \
      --judge base=results/judge/base.jsonl proj_ends=results/judge/freeze1.jsonl grpo=results/judge/grpo.jsonl

需要的输入（有哪个画哪个，缺的部分自动跳过）：
  results/metrics.json      eval/score.py 生成
  results/per_sample.csv    eval/score.py 生成
  results/grpo_log.csv      rl/grpo_caption.py 生成
  results/scaling.json      可选，数据规模实验：{"700": CIDEr, "2000": CIDEr, "全量(N)": CIDEr}
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, GRAY, ORANGE = "#2a78d6", "#8a8984", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def chart_cider(m):
    names = list(m["systems"])
    vals = [m["systems"][n]["CIDEr"] for n in names]
    lo = [m["systems"][n]["CIDEr_ci"][0] for n in names]
    hi = [m["systems"][n]["CIDEr_ci"][1] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(names) + 1.0))
    y = list(range(len(names)))[::-1]
    for yi, n, v, l, h in zip(y, names, vals, lo, hi):
        c = GRAY if n == m["baseline"] else BLUE
        ax.plot([l, h], [yi, yi], color=c, linewidth=2, solid_capstyle="round")
        ax.plot(v, yi, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(h, yi, f"  {v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names, color=INK)
    ax.set_xlabel("Test CIDEr-D (point = mean, line = 95% bootstrap CI)", color=INK2, fontsize=9)
    _style(ax)
    return _png(fig)


def chart_delta(m):
    vs = m["vs_baseline"]
    if not vs:
        return None
    names = list(vs)
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(names) + 1.0))
    y = list(range(len(names)))[::-1]
    ax.axvline(0, color=INK2, linewidth=1)
    for yi, n in zip(y, names):
        r = vs[n]
        c = BLUE if r["significant"] else GRAY
        ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=c, linewidth=2, solid_capstyle="round")
        ax.plot(r["mean_diff"], yi, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=2)
        tag = "significant" if r["significant"] else "n.s."
        ax.text(r["ci_high"], yi, f"  {r['mean_diff']:+.3f} ({tag})", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names, color=INK)
    ax.set_xlabel(f"ΔCIDEr-D vs {m['baseline']} (paired bootstrap 95% CI; grey = interval crosses 0)", color=INK2, fontsize=9)
    _style(ax)
    return _png(fig)


def chart_grpo(path):
    if not os.path.exists(path):
        return None, None
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    tr = [r for r in rows if r["reward"] not in ("", "nan")]
    dv = [r for r in rows if r["dev_cider"] != ""]
    figs = []
    fig, ax = plt.subplots(figsize=(6.4, 3))
    xs = [int(r["step"]) for r in tr]
    raw = [float(r["cider"]) for r in tr]
    k = 10
    smooth = [sum(raw[max(0, i - k + 1): i + 1]) / len(raw[max(0, i - k + 1): i + 1]) for i in range(len(raw))]
    ax.plot(xs, raw, color=BLUE, alpha=0.25, linewidth=1)
    ax.plot(xs, smooth, color=BLUE, linewidth=2, label="train sample CIDEr (10-step avg)")
    ax.plot([int(r["step"]) for r in dv], [float(r["dev_cider"]) for r in dv], "o-", color=ORANGE, linewidth=2,
            markersize=6, markeredgecolor="white", label="dev CIDEr (greedy)")
    ax.set_xlabel("GRPO step", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    figs.append(_png(fig))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, key, lab in ((axes[0], "kl", "KL to SFT model"), (axes[1], "length", "caption length (tokens)")):
        vals = [float(r[key]) for r in tr if r[key] not in ("", "nan")]
        ax.plot(xs[: len(vals)], vals, color=BLUE, linewidth=1.5)
        ax.set_title(lab, fontsize=9, color=INK)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    figs.append(_png(fig))
    return figs


def chart_scaling(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path, encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ks = list(d)
    ax.plot(range(len(ks)), [d[k] for k in ks], "o-", color=BLUE, linewidth=2, markersize=8, markeredgecolor="white")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_xlabel("training captions", color=INK2, fontsize=9)
    ax.set_ylabel("test CIDEr-D", color=INK2, fontsize=9)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    return _png(fig)


def error_types(judges):
    out = {}
    for name, path in judges.items():
        if os.path.exists(path):
            c = Counter(json.loads(l).get("error_type", "") for l in open(path, encoding="utf-8") if l.strip())
            out[name] = c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--test", default="data/out/test_eval.parquet")
    ap.add_argument("--judge", nargs="*", default=[])
    ap.add_argument("--compare", nargs=2, default=None, help="案例对比的两个方案，默认 baseline 和最后一个")
    ap.add_argument("--n_cases", type=int, default=6)
    a = ap.parse_args()

    m = json.load(open(os.path.join(a.results, "metrics.json"), encoding="utf-8"))
    names = list(m["systems"])
    A, B = a.compare or (m["baseline"], names[-1])
    judges = dict(x.split("=", 1) for x in a.judge)

    # 表格
    rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{r['CIDEr']:.3f}</td><td>[{r['CIDEr_ci'][0]:.3f}, {r['CIDEr_ci'][1]:.3f}]</td>"
        f"<td>{r['BLEU4']:.4f}</td><td>{r['avg_len']:.1f}</td><td>{r['repetition']:.3f}</td>"
        f"<td>{(lambda j: f'{j:.2f}' if j is not None else '—')(m.get('judge_mean', {}).get(n, {}).get('mean'))}</td></tr>"
        for n, r in m["systems"].items()
    )
    delta_rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{r['mean_diff']:+.3f}</td><td>[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]</td>"
        f"<td>{r['p_value']:.3f}</td><td>{'是' if r['significant'] else '否'}</td></tr>"
        for n, r in m["vs_baseline"].items()
    )
    agree = ""
    if "human_agreement" in m:
        h = m["human_agreement"]
        agree = "".join(
            f"<tr><td>{k}</td><td>{v['spearman']:.3f}</td><td>{v['spearman_p']:.3g}</td><td>{v['kendall']:.3f}</td><td>{v['n']}</td></tr>"
            for k, v in h.items() if isinstance(v, dict)
        )
        agree = f"<h2>自动指标与人工评分的一致性（方案：{html.escape(h['system'])}）</h2><table><tr><th>指标</th><th>Spearman ρ</th><th>p</th><th>Kendall τ</th><th>n</th></tr>{agree}</table>"

    et = error_types(judges)
    et_html = ""
    if et:
        cats = sorted({c for v in et.values() for c in v})
        et_html = "<h2>错误类型分布（大模型裁判标注）</h2><table><tr><th>方案</th>" + "".join(f"<th>{html.escape(c)}</th>" for c in cats) + "</tr>"
        for n, c in et.items():
            tot = sum(c.values())
            et_html += f"<tr><td>{html.escape(n)}</td>" + "".join(f"<td>{c[k] / tot:.0%}</td>" for k in cats) + "</tr>"
        et_html += "</table>"

    # 案例：B 相对 A 提升最多 / 下降最多
    cases = ""
    ps = os.path.join(a.results, "per_sample.csv")
    if os.path.exists(ps) and os.path.exists(a.test):
        import pandas as pd

        imgs = {str(r["id"]): bytes(r["image_bytes"]) for _, r in pd.read_parquet(a.test).iterrows()}
        sample = list(csv.DictReader(open(ps, encoding="utf-8")))
        sample.sort(key=lambda r: float(r[f"{B}_cider"]) - float(r[f"{A}_cider"]))
        half = a.n_cases // 2
        pick = [("提升最多", r) for r in sample[::-1][:half]] + [("下降最多", r) for r in sample[:half]]
        for tag, r in pick:
            img = base64.b64encode(imgs.get(r["id"], b"")).decode()
            cases += (
                f"<div class='case'><img src='data:image/jpeg;base64,{img}' alt=''/><div>"
                f"<p class='tag'>{tag}</p><p><b>参考：</b>{html.escape(r['refs'])}</p>"
                f"<p><b>{html.escape(A)}</b>（CIDEr {float(r[f'{A}_cider']):.2f}）：{html.escape(r[f'{A}_caption'])}</p>"
                f"<p><b>{html.escape(B)}</b>（CIDEr {float(r[f'{B}_cider']):.2f}）：{html.escape(r[f'{B}_caption'])}</p></div></div>"
            )
        cases = f"<h2>案例对比：{html.escape(B)} vs {html.escape(A)}</h2>{cases}"

    def img(src, alt):
        return f"<img class='chart' src='{src}' alt='{alt}'/>" if src else ""

    grpo = chart_grpo(os.path.join(a.results, "grpo_log.csv"))
    grpo_html = ""
    if grpo and grpo[0]:
        grpo_html = "<h2>GRPO 训练曲线</h2>" + img(grpo[0], "GRPO reward and dev CIDEr") + img(grpo[1], "KL and length") + \
            "<p class='note'>KL 持续上升而 dev CIDEr 不涨、或长度突然变化，通常意味着在钻奖励的空子（reward hacking）。</p>"
    scaling = chart_scaling(os.path.join(a.results, "scaling.json"))

    page = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>MiniMind-V 中文图像描述：SFT 消融 + GRPO + 评测可靠性</title>
<style>
body{{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:920px;margin:40px auto;padding:0 20px;color:{INK};line-height:1.6}}
h1{{font-size:24px}} h2{{font-size:18px;margin-top:36px;border-top:1px solid {GRID};padding-top:20px}}
table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid {GRID};padding:6px 8px;text-align:left}} th{{color:{INK2};font-weight:600}}
.chart{{max-width:100%;display:block;margin:12px 0}} .note{{color:{INK2};font-size:13px}}
.case{{display:flex;gap:16px;margin:16px 0;align-items:flex-start}} .case img{{width:180px;border-radius:6px}}
.case p{{margin:2px 0;font-size:14px}} .tag{{color:{INK2};font-size:12px}}
</style></head><body>
<h1>MiniMind-V 中文图像描述：SFT 消融 + GRPO + 评测可靠性</h1>
<p class="note">测试集 {m['n_test']} 张图；CIDEr-D 分词方式：{m['tokenizer']}；置信区间为 2000 次 bootstrap 重采样。</p>
<h2>各方案结果</h2>{img(chart_cider(m), "CIDEr by system")}
<table><tr><th>方案</th><th>CIDEr-D</th><th>95% CI</th><th>BLEU-4</th><th>平均长度</th><th>重复率</th><th>裁判均分</th></tr>{rows}</table>
<h2>相对基线（{html.escape(m['baseline'])}）的提升是否显著</h2>{img(chart_delta(m), "Delta CIDEr")}
<table><tr><th>方案</th><th>ΔCIDEr</th><th>95% CI</th><th>p（单侧）</th><th>显著</th></tr>{delta_rows}</table>
{grpo_html}
{"<h2>数据规模曲线</h2>" + img(scaling, "data scaling") if scaling else ""}
{agree}{et_html}{cases}
</body></html>"""
    out = os.path.join(a.results, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print("写出", out)


if __name__ == "__main__":
    main()
