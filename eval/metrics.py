"""
中文图像描述的自动评测指标：BLEU-4 和 CIDEr-D。

为什么自己实现而不是用 pycocoevalcap：
1. pycocoevalcap 的分词器（PTBTokenizer）是给英文用的，还依赖 Java；
2. GRPO 训练时要给"每一条"生成结果算奖励，需要逐样本分数，自己实现更方便；
3. 面试时你能讲清楚每一行在算什么。

实现与 coco-caption 官方 CIDEr-D 一致（sigma=6，长度惩罚，clip，乘 10）。
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence

_PUNCT = re.compile(r"[\s，。！？、；：“”‘’（）《》【】,.!?;:'\"()\[\]<>…—\-]+")


def tokenize(text: str, mode: str = "char") -> List[str]:
    """把一句中文切成 token。

    mode="char"：按字切（不依赖任何包，中文 caption 评测里很常用）；
    mode="jieba"：按词切（需要 pip install jieba）。
    """
    text = text.strip()
    if mode == "jieba":
        import jieba  # 延迟导入，没装也不影响 char 模式

        return [w for w in jieba.lcut(text) if not _PUNCT.fullmatch(w)]
    return [c for c in _PUNCT.sub("", text)]


def _ngrams(tokens: Sequence[str], n_max: int = 4) -> Counter:
    c = Counter()
    for n in range(1, n_max + 1):
        for i in range(len(tokens) - n + 1):
            c[tuple(tokens[i : i + n])] += 1
    return c


# ---------------------------------------------------------------- CIDEr-D
class CiderD:
    """CIDEr-D。IDF（文档频率）由一个固定的参考语料算出。

    用法：
        cider = CiderD(all_reference_lists)        # 用训练集或测试集的参考描述建 IDF
        s = cider.score("一只狗在草地上跑", ["一只黑狗在草地上奔跑", ...])
    """

    def __init__(self, refs_corpus: Iterable[Sequence[str]], n: int = 4, sigma: float = 6.0, tok: str = "char"):
        self.n, self.sigma, self.tok = n, sigma, tok
        self.df: Counter = Counter()
        num_images = 0
        for refs in refs_corpus:
            num_images += 1
            seen = set()
            for r in refs:
                seen.update(_ngrams(tokenize(r, tok), n).keys())
            self.df.update(seen)  # 每张图里出现过的 n-gram 只记一次
        if num_images == 0:
            raise ValueError("参考语料为空")
        self.log_num_images = math.log(float(num_images))

    def _vec(self, counts: Counter):
        vec = [defaultdict(float) for _ in range(self.n)]
        norm = [0.0] * self.n
        length = 0
        for gram, tf in counts.items():
            k = len(gram) - 1
            df = math.log(max(1.0, self.df[gram]))
            vec[k][gram] = float(tf) * (self.log_num_images - df)
            norm[k] += vec[k][gram] ** 2
            if k == 1:  # 与官方实现一致：用 bigram 计数当"长度"
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def _sim(self, vh, vr, nh, nr, lh, lr):
        delta = float(lh - lr)
        val = [0.0] * self.n
        for k in range(self.n):
            for gram, w in vh[k].items():
                # CIDEr-D 的 clip：候选里的权重不能超过参考里的
                val[k] += min(w, vr[k][gram]) * vr[k][gram]
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= nh[k] * nr[k]
            val[k] *= math.e ** (-(delta**2) / (2 * self.sigma**2))  # 长度惩罚
        return val

    def score(self, cand: str, refs: Sequence[str]) -> float:
        vh, nh, lh = self._vec(_ngrams(tokenize(cand, self.tok), self.n))
        total = [0.0] * self.n
        for r in refs:
            vr, nr, lr = self._vec(_ngrams(tokenize(r, self.tok), self.n))
            for k, v in enumerate(self._sim(vh, vr, nh, nr, lh, lr)):
                total[k] += v
        return float(sum(total) / self.n / len(refs) * 10.0)

    def corpus_score(self, cands: Dict[str, str], refs: Dict[str, Sequence[str]]):
        """返回 (整体分数, 每个样本的分数 dict)。整体分数 = 逐样本分数的平均。"""
        per = {k: self.score(cands[k], refs[k]) for k in cands}
        return sum(per.values()) / max(1, len(per)), per


# ---------------------------------------------------------------- BLEU
def _bleu_stats(cand_tok, refs_tok, n_max=4):
    c_ngr = _ngrams(cand_tok, n_max)
    max_ref = Counter()
    for r in refs_tok:
        for g, v in _ngrams(r, n_max).items():
            max_ref[g] = max(max_ref[g], v)
    match, total = [0] * n_max, [0] * n_max
    for g, v in c_ngr.items():
        k = len(g) - 1
        total[k] += v
        match[k] += min(v, max_ref[g])
    c_len = len(cand_tok)
    r_len = min((abs(len(r) - c_len), len(r)) for r in refs_tok)[1]  # 最接近的参考长度
    return match, total, c_len, r_len


def _combine(match, total, c_len, r_len, smooth: bool):
    logs = []
    for m, t in zip(match, total):
        if smooth:  # 加一平滑，单句 BLEU 才不会动不动是 0
            m, t = m + 1, t + 1
        if m == 0 or t == 0:
            return 0.0
        logs.append(math.log(m / t))
    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / max(c_len, 1))
    return bp * math.exp(sum(logs) / len(logs))


def sentence_bleu(cand: str, refs: Sequence[str], tok: str = "char") -> float:
    m, t, c, r = _bleu_stats(tokenize(cand, tok), [tokenize(x, tok) for x in refs])
    return _combine(m, t, c, r, smooth=True)


def corpus_bleu(cands: Dict[str, str], refs: Dict[str, Sequence[str]], tok: str = "char") -> float:
    M, T, C, R = [0] * 4, [0] * 4, 0, 0
    for k in cands:
        m, t, c, r = _bleu_stats(tokenize(cands[k], tok), [tokenize(x, tok) for x in refs[k]])
        M = [a + b for a, b in zip(M, m)]
        T = [a + b for a, b in zip(T, t)]
        C, R = C + c, R + r
    return _combine(M, T, C, R, smooth=False)


# ---------------------------------------------------------------- 简单的退化检测（GRPO 防 reward hacking 用）
def repetition_ratio(text: str, n: int = 3, tok: str = "char") -> float:
    """重复 n-gram 占比。模型学会"堆砌高频词骗 CIDEr"时这个值会飙升。"""
    t = tokenize(text, tok)
    grams = [tuple(t[i : i + n]) for i in range(len(t) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)
