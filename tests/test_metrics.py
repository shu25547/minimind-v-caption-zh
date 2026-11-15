"""运行：python -m pytest tests -q   （或 python tests/test_metrics.py）"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.metrics import CiderD, corpus_bleu, repetition_ratio, sentence_bleu, tokenize  # noqa: E402
from eval.stats import paired_bootstrap, rank_corr, weighted_kappa  # noqa: E402

REFS = {
    "a": ["一只黑狗在草地上奔跑", "黑色的狗在绿草地上跑"],
    "b": ["两个孩子在海边玩沙子", "海滩上两个小孩在堆沙堡"],
    "c": ["一个男人骑着自行车穿过街道", "男子在街上骑车"],
}


def test_tokenize():
    assert tokenize("一只狗，在跑。") == ["一", "只", "狗", "在", "跑"]


def test_cider_identical_is_10():
    c = CiderD(REFS.values())
    s = c.score("一只黑狗在草地上奔跑", ["一只黑狗在草地上奔跑"])
    assert abs(s - 10.0) < 1e-6, s


def test_cider_ranking():
    c = CiderD(REFS.values())
    good = c.score("一只黑狗在草地上跑", REFS["a"])
    bad = c.score("两个孩子在海边", REFS["a"])
    empty = c.score("", REFS["a"])
    assert good > bad >= 0 and empty == 0.0


def test_cider_length_penalty():
    c = CiderD(REFS.values())
    normal = c.score("一只黑狗在草地上奔跑", REFS["a"])
    padded = c.score("一只黑狗在草地上奔跑" * 3, REFS["a"])
    assert normal > padded


def test_bleu():
    assert abs(sentence_bleu("一只黑狗在草地上奔跑", ["一只黑狗在草地上奔跑"]) - 1.0) < 1e-9
    cands = {k: v[0] for k, v in REFS.items()}
    assert abs(corpus_bleu(cands, REFS) - 1.0) < 1e-9
    assert sentence_bleu("狗", REFS["a"]) < 0.3


def test_repetition():
    assert repetition_ratio("一只狗一只狗一只狗一只狗") > 0.5
    assert repetition_ratio("一只黑狗在草地上奔跑") == 0.0


def test_stats():
    a = {str(i): 1.0 for i in range(100)}
    b = {str(i): 1.5 + (i % 3) * 0.01 for i in range(100)}
    r = paired_bootstrap(a, b)
    assert r["significant"] and r["ci_low"] > 0
    same = paired_bootstrap(a, a)
    assert not same["significant"]
    rc = rank_corr({str(i): i for i in range(20)}, {str(i): i * 2 for i in range(20)})
    assert rc["spearman"] > 0.99
    assert abs(weighted_kappa({"1": 1, "2": 5, "3": 3}, {"1": 1, "2": 5, "3": 3}) - 1.0) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
