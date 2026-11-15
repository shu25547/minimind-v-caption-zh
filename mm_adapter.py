"""
MiniMind-V 模型接口适配层：本项目里所有脚本只通过这里和模型打交道。

为什么要单独一层：MiniMind-V 仓库更新很快。本项目按固定版本 1862b633 核对过（SigLIP2 + 64 个图像 token），
不同版本的加载/生成写法略有差异。万一下面某个函数和你手里的版本对不上，
只需要改这一个文件——对照仓库根目录的 eval_vlm.py 里"加载模型"和"model.generate(...)"那几行改。

先自检：
    python mm_adapter.py --minimind_dir /root/minimind-v --weight sft_vlm --image /root/minimind-v/dataset/eval_images/某张图.jpg
能打印出一句描述，说明这一层是通的。
"""
from __future__ import annotations

import argparse
import io
import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import torch

DEFAULT_PROMPT = "<image>\n请用一句话描述这张图片。"


@dataclass
class MMConfig:
    minimind_dir: str  # minimind-v 仓库根目录
    weight: str = "sft_vlm"  # out/ 下的权重前缀，如 sft_vlm、grpo_vlm
    hidden_size: int = 768
    num_hidden_layers: int = 8
    use_moe: bool = False
    weight_path: Optional[str] = None  # 直接指定 .pth 路径时优先使用
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _import_repo(minimind_dir: str):
    minimind_dir = os.path.abspath(minimind_dir)
    if minimind_dir not in sys.path:
        sys.path.insert(0, minimind_dir)
    from model.model_vlm import MiniMindVLM, VLMConfig  # noqa: E402

    return MiniMindVLM, VLMConfig


def load_model(cfg: MMConfig):
    """返回 (model, tokenizer, preprocess)。权重格式与官方一致：半精度、不含 vision_encoder。"""
    from transformers import AutoTokenizer

    MiniMindVLM, VLMConfig = _import_repo(cfg.minimind_dir)
    vcfg = VLMConfig(hidden_size=cfg.hidden_size, num_hidden_layers=cfg.num_hidden_layers, use_moe=cfg.use_moe)
    vision_path = os.path.join(cfg.minimind_dir, "model", "siglip2-base-p32-256-ve")
    model = MiniMindVLM(vcfg, vision_model_path=vision_path)
    path = cfg.weight_path or os.path.join(cfg.minimind_dir, "out", f"{cfg.weight}_{cfg.hidden_size}.pth")
    state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("vision_encoder")]
    if bad_missing or unexpected:
        print(f"[adapter] 注意：缺失 {len(bad_missing)} 个、多余 {len(unexpected)} 个参数（vision_encoder 缺失是正常的）")
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(cfg.minimind_dir, "model"))
    preprocess = getattr(model, "processor", None)
    model = model.to(cfg.device)
    return model, tokenizer, preprocess


def image_token_string(model) -> str:
    """图片占位符要重复 image_token_len 次（64 个），和官方 eval_vlm.py 一致。
    只放 1 个的话，模型只能看到 64 个视觉 token 里的第 1 个，描述质量会严重下降。"""
    c = model.config
    tok = getattr(c, "image_special_token", None) or "<|image_pad|>"
    return tok * int(getattr(c, "image_token_len", 64))


def pixel_values_for(model, preprocess, image_bytes: bytes, device: str):
    """图片字节 -> 模型需要的 pixel_values（形状由仓库自己的 image2tensor 决定）。"""
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    pv = model.__class__.image2tensor(img, preprocess)
    if hasattr(pv, "keys"):
        return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in pv.items()}
    pv = pv.to(device)
    # 统一成 [batch, 图片数, C, H, W]（5 维），与官方 eval_vlm.py 里 image2tensor(...).unsqueeze(0) 的写法一致
    while pv.dim() < 5:
        pv = pv.unsqueeze(0)
    return pv


def repeat_pixels(pv, n: int):
    """把一张图的 pixel_values 复制 n 份（GRPO 一张图采样 n 条时用）。"""
    if n == 1:
        return pv
    if hasattr(pv, "keys"):
        return {k: (v.repeat_interleave(n, dim=0) if torch.is_tensor(v) else v) for k, v in pv.items()}
    return pv.repeat_interleave(n, dim=0)


def build_prompt_ids(model, tokenizer, prompt: str = DEFAULT_PROMPT, device: str = "cuda"):
    text = prompt.replace("<image>", image_token_string(model))
    msgs = [{"role": "user", "content": text}]
    try:  # 固定版本的模板支持 open_thinking，评测时关掉"思考"，和官方 eval_vlm.py 默认一致
        chat = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    except TypeError:
        chat = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(chat, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


@torch.no_grad()
def generate(model, tokenizer, pixel_values, prompt_ids, attn, n: int = 1, do_sample: bool = False,
             temperature: float = 1.0, top_p: float = 0.95, max_new_tokens: int = 64) -> torch.Tensor:
    """返回只含"新生成部分"的 token id，形状 [n, L]。

    评测时 do_sample=False（贪心解码，结果可复现）；GRPO 采样时 do_sample=True。
    """
    kwargs = dict(
        inputs=prompt_ids.repeat(n, 1),
        attention_mask=attn.repeat(n, 1),
        pixel_values=repeat_pixels(pixel_values, n),
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        kwargs.update(temperature=temperature, top_p=top_p)
    out = model.generate(**kwargs)
    if out.shape[1] > prompt_ids.shape[1] and torch.equal(out[:, : prompt_ids.shape[1]], prompt_ids.repeat(n, 1)):
        out = out[:, prompt_ids.shape[1] :]  # 有的版本返回 prompt+生成，这里统一只保留生成部分
    return out


def decode(tokenizer, ids: torch.Tensor) -> List[str]:
    texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
    return [t.strip() for t in texts]


def forward_logits(model, input_ids, attention_mask, pixel_values):
    out = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values)
    return out.logits if hasattr(out, "logits") else out[0]


def caption(model, tokenizer, preprocess, image_bytes: bytes, prompt: str = DEFAULT_PROMPT, device: str = "cuda", **gen):
    pv = pixel_values_for(model, preprocess, image_bytes, device)
    ids, attn = build_prompt_ids(model, tokenizer, prompt, device)
    return decode(tokenizer, generate(model, tokenizer, pv, ids, attn, **gen))[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="自检：给一张图生成一句描述")
    ap.add_argument("--minimind_dir", required=True)
    ap.add_argument("--weight", default="sft_vlm")
    ap.add_argument("--image", required=True)
    a = ap.parse_args()
    cfg = MMConfig(minimind_dir=a.minimind_dir, weight=a.weight)
    m, t, p = load_model(cfg)
    m.eval()
    with open(a.image, "rb") as f:
        print(caption(m, t, p, f.read(), device=cfg.device))
