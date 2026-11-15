"""
在 SFT 之后用 GRPO 做强化学习微调，奖励 = CIDEr-D（对照参考描述）- 重复惩罚。

思路一句话：同一张图采样 G 条描述，组内比较——比组平均好的描述提高概率，比平均差的降低概率；
再加一个 KL 项，防止模型离 SFT 模型太远、学会"骗奖励"。

和经典方法的关系（面试加分点）：图像描述领域早就有 SCST（Self-Critical Sequence Training，
用贪心解码的 CIDEr 当基线做策略梯度）。GRPO 是把基线换成"同组采样的平均奖励"，并按组内标准差归一化，
不需要额外的价值网络。所以这个实验本质上是"把 DeepSeek 推广的 GRPO 用在一个经典的 CIDEr 优化任务上"。

运行（单卡 3090/4090 即可，先跑 50 步看曲线正常再跑满）：
  python rl/grpo_caption.py --minimind_dir /root/minimind-v \
      --init_weight /root/minimind-v/out/sft_vlm_768.pth \
      --train data/out/train_eval.parquet --dev data/out/dev_eval.parquet \
      --out_weight results/weights/grpo_vlm_768.pth --steps 300
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import re
import sys
import time

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mm_adapter as mm  # noqa: E402
from eval.metrics import CiderD, repetition_ratio  # noqa: E402


def set_trainable(model, mode: str):
    """mode: proj = 只训投影层；proj_ends = 投影层 + LLM 首末层（和官方 SFT 默认一致）；all = 除视觉编码器外全训。"""
    idx = [int(m.group(1)) for n, _ in model.named_parameters() if (m := re.search(r"layers\.(\d+)\.", n))]
    last = max(idx) if idx else -1
    n_train = 0
    for n, p in model.named_parameters():
        if n.startswith("vision_encoder"):
            ok = False
        elif mode == "all":
            ok = True
        elif "vision_proj" in n:
            ok = True
        elif mode == "proj_ends":
            ok = bool(re.search(rf"layers\.(0|{last})\.", n))
        else:
            ok = False
        p.requires_grad = ok
        n_train += p.numel() if ok else 0
    print(f"[grpo] 可训练参数 {n_train / 1e6:.2f}M（模式 {mode}）")


def completion_mask(comp: torch.Tensor, eos_id: int) -> torch.Tensor:
    """第一个 eos（含）之前为 1，之后为 0。"""
    is_eos = comp == eos_id
    first = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full_like(is_eos[:, 0], comp.shape[1], dtype=torch.long))
    ar = torch.arange(comp.shape[1], device=comp.device).unsqueeze(0)
    return (ar <= first.unsqueeze(1)).float()


def token_logp(model, prompt_ids, prompt_attn, comp, mask, pv):
    G = comp.shape[0]
    full = torch.cat([prompt_ids.repeat(G, 1), comp], 1)
    attn = torch.cat([prompt_attn.repeat(G, 1), mask.long()], 1)
    logits = mm.forward_logits(model, full, attn, mm.repeat_pixels(pv, G))
    P = prompt_ids.shape[1]
    logits = logits[:, P - 1 : -1, :].float()  # 第 t 个位置的 logits 预测第 t+1 个 token
    return torch.gather(F.log_softmax(logits, -1), 2, comp.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def evaluate(model, tok, pre, prompt, data, cider, device, max_new_tokens):
    model.eval()
    caps = {}
    for k, img, _ in data:
        pv = mm.pixel_values_for(model, pre, img, device)
        caps[k] = mm.decode(tok, mm.generate(model, tok, pv, *prompt, n=1, do_sample=False, max_new_tokens=max_new_tokens))[0]
    score, _ = cider.corpus_score(caps, {k: r for k, _, r in data})
    return score, caps


def load_split(path):
    df = pd.read_parquet(path)
    return [(str(r["id"]), bytes(r["image_bytes"]), json.loads(r["refs"])) for _, r in df.iterrows()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimind_dir", required=True)
    ap.add_argument("--init_weight", required=True, help="SFT 后的权重")
    ap.add_argument("--train", default="data/out/train_eval.parquet")
    ap.add_argument("--dev", default="data/out/dev_eval.parquet")
    ap.add_argument("--out_weight", default="results/weights/grpo_vlm_768.pth")
    ap.add_argument("--log", default="results/grpo_log.csv")
    ap.add_argument("--trainable", default="proj_ends", choices=["proj", "proj_ends", "all"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch_images", type=int, default=8)
    ap.add_argument("--group", type=int, default=6, help="每张图采样几条（GRPO 的 G）")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL 系数")
    ap.add_argument("--rep_penalty", type=float, default=1.0, help="重复 n-gram 惩罚系数")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg = mm.MMConfig(minimind_dir=a.minimind_dir, weight_path=a.init_weight)
    dev = cfg.device
    model, tok, pre = mm.load_model(cfg)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad = False
    set_trainable(model, a.trainable)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)

    train, devset = load_split(a.train), load_split(a.dev)
    cider_train = CiderD([r for _, _, r in train])  # 奖励用训练集参考建 IDF
    cider_dev = CiderD([r for _, _, r in devset])
    prompt = mm.build_prompt_ids(model, tok, mm.DEFAULT_PROMPT, dev)
    eos = tok.eos_token_id
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)

    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.out_weight) or ".", exist_ok=True)
    logf = open(a.log, "w", newline="", encoding="utf-8")
    w = csv.writer(logf)
    w.writerow(["step", "reward", "cider", "repetition", "kl", "length", "zero_std_frac", "dev_cider", "seconds"])

    best, _ = evaluate(model, tok, pre, prompt, devset, cider_dev, dev, a.max_new_tokens)
    print(f"[grpo] step 0  dev CIDEr = {best:.4f}（SFT 起点）")
    w.writerow([0, "", "", "", "", "", "", round(best, 4), 0])
    t0 = time.time()

    for step in range(1, a.steps + 1):
        batch = random.sample(train, a.batch_images)
        stats = {"reward": [], "cider": [], "rep": [], "kl": [], "len": [], "zero": 0}
        opt.zero_grad(set_to_none=True)
        for _, img, refs in batch:
            pv = mm.pixel_values_for(model, pre, img, dev)
            model.eval()
            comp = mm.generate(model, tok, pv, *prompt, n=a.group, do_sample=True, temperature=a.temperature,
                               top_p=a.top_p, max_new_tokens=a.max_new_tokens)
            texts = mm.decode(tok, comp)
            ciders = [cider_train.score(t, refs) for t in texts]
            reps = [repetition_ratio(t) for t in texts]
            r = torch.tensor([c - a.rep_penalty * p for c, p in zip(ciders, reps)], device=dev)
            stats["reward"] += r.tolist(); stats["cider"] += ciders; stats["rep"] += reps
            if r.std() < 1e-6:  # 组内奖励完全一样，没有学习信号
                stats["zero"] += 1
                continue
            adv = (r - r.mean()) / (r.std() + 1e-4)
            mask = completion_mask(comp, eos)
            stats["len"] += mask.sum(1).tolist()
            model.train()
            with amp:
                logp = token_logp(model, *prompt, comp, mask, pv)
                with torch.no_grad():
                    ref_logp = token_logp(ref, *prompt, comp, mask, pv)
            d = ref_logp - logp
            kl = torch.exp(d) - d - 1  # k3 估计，恒非负
            per_tok = -adv.unsqueeze(1) * torch.exp(logp - logp.detach()) + a.beta * kl
            loss = ((per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)).mean() / a.batch_images
            loss.backward()
            stats["kl"].append(((kl * mask).sum() / mask.sum()).item())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        mean = lambda x: sum(x) / len(x) if x else float("nan")  # noqa: E731
        dev_c = ""
        if step % a.eval_every == 0 or step == a.steps:
            dev_c, caps = evaluate(model, tok, pre, prompt, devset, cider_dev, dev, a.max_new_tokens)
            ex = list(caps.items())[:3]
            print(f"[grpo] step {step}  dev CIDEr = {dev_c:.4f}  样例：{ex}")
            if dev_c > best:
                best = dev_c
                torch.save({k: v.half() for k, v in model.state_dict().items() if not k.startswith("vision_encoder")}, a.out_weight)
                print(f"[grpo]   新的最佳，已保存到 {a.out_weight}")
            dev_c = round(dev_c, 4)
        row = [step, mean(stats["reward"]), mean(stats["cider"]), mean(stats["rep"]), mean(stats["kl"]),
               mean(stats["len"]), stats["zero"] / a.batch_images, dev_c, round(time.time() - t0)]
        w.writerow([round(x, 4) if isinstance(x, float) else x for x in row])
        logf.flush()
        if step % 5 == 0:
            print(f"[grpo] step {step}  reward {row[1]:.3f}  cider {row[2]:.3f}  kl {row[4]:.4f}  len {row[5]:.1f}")
    logf.close()
    last = a.out_weight.replace(".pth", "_last.pth")
    torch.save({k: v.half() for k, v in model.state_dict().items() if not k.startswith("vision_encoder")}, last)
    if not os.path.exists(a.out_weight):
        print("[grpo] 注意：dev CIDEr 始终没有超过 SFT 起点——这本身也是一个结论，去看 grpo_log.csv 里 reward 和 kl 的走势")
    print(f"[grpo] 完成。最佳 dev CIDEr = {best:.4f}；最后一步权重存于 {last}")


if __name__ == "__main__":
    main()
