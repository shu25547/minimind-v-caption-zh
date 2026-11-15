"""
统计分析：这是你作为统计硕士和别人拉开差距的部分。

1. paired_bootstrap：两个方案在同一批测试样本上的分数差，给出 95% 置信区间和单侧 p 值。
   测试集只有 150 条时，CIDEr 差 2 分可能只是噪声——区间跨过 0 就不能说"显著更好"。
2. rank_corr：自动指标（BLEU/CIDEr/LLM 裁判）和人工评分的 Spearman / Kendall 相关。
3. weighted_kappa：两个打分者（如 LLM 裁判 vs 人工，都是 1-5 分）的一致性。
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats as sps


def bootstrap_ci(x: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap(a: Dict[str, float], b: Dict[str, float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """方案 B 相对方案 A 的提升（B - A）。两边必须是同一批样本 id。

    返回 dict：mean_diff、ci_low、ci_high、p_value（B 不优于 A 的概率，单侧）。
    为什么是"配对"：同一张图对两个方案的难度一样，配对能消掉图片难度带来的方差。
    """
    keys = sorted(set(a) & set(b))
    if len(keys) < len(a) or len(keys) < len(b):
        print(f"[warn] 两个方案的样本 id 不完全一致，只用共同的 {len(keys)} 条")
    d = np.array([b[k] - a[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {
        "n": len(d),
        "mean_diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": float((boots <= 0).mean()),
        "significant": bool(lo > 0 or hi < 0),
    }


def rank_corr(auto: Dict[str, float], human: Dict[str, float]):
    keys = sorted(set(auto) & set(human))
    x = [auto[k] for k in keys]
    y = [human[k] for k in keys]
    rho, p_rho = sps.spearmanr(x, y)
    tau, p_tau = sps.kendalltau(x, y)
    return {"n": len(keys), "spearman": float(rho), "spearman_p": float(p_rho), "kendall": float(tau), "kendall_p": float(p_tau)}


def weighted_kappa(r1: Dict[str, int], r2: Dict[str, int], categories=(1, 2, 3, 4, 5)):
    """二次加权 Cohen's kappa。1 = 完全一致，0 = 和随机一样。"""
    keys = sorted(set(r1) & set(r2))
    cats = list(categories)
    k = len(cats)
    pos = {c: i for i, c in enumerate(cats)}
    obs = np.zeros((k, k))
    for key in keys:
        obs[pos[int(r1[key])], pos[int(r2[key])]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    return float(1 - (w * obs).sum() / (w * exp).sum())
