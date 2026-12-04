"""Qwen2.5-VL 部分的公共函数：读数据、拼对话、换算视觉 token。

视觉 token 怎么算（面试常问）：
  Qwen2.5-VL 的 ViT 把图片切成 14×14 像素的 patch，再把相邻 2×2 个 patch 合并成 1 个 token
  送进语言模型，所以 1 个视觉 token 对应 28×28 = 784 个像素。
  一张 500×375 的 Flickr 图约 18.7 万像素 ≈ 240 个视觉 token。
  通过 processor 的 max_pixels 限制像素上限，就能控制视觉 token 数（分辨率越低，token 越少、越快）。
"""
from __future__ import annotations

import io
import json

import pandas as pd
from PIL import Image

PROMPT = "请用一句话简短描述这张图片。"
PIXELS_PER_TOKEN = 28 * 28


def tokens_to_pixels(n_tokens: int) -> int:
    return int(n_tokens) * PIXELS_PER_TOKEN


def to_bytes(x) -> bytes:
    """parquet 里的图片可能是 bytes，也可能是只有一个元素的列表。"""
    if isinstance(x, (bytes, bytearray)):
        return bytes(x)
    return bytes(x[0])


def to_pil(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("RGB")


def messages(answer: str | None = None, prompt: str = PROMPT):
    """Qwen2.5-VL 的对话格式：用户一轮（图 + 指令），训练时再加助手一轮（标准描述）。"""
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def load_train(path: str):
    """训练集 parquet（prepare_data.py 产出）：每行一条描述，conversations 是 JSON 字符串。"""
    df = pd.read_parquet(path)
    rows = []
    for _, r in df.iterrows():
        conv = r["conversations"]
        conv = json.loads(conv) if isinstance(conv, str) else list(conv)
        ans = [c["content"] for c in conv if c.get("role") == "assistant"]
        if ans:
            rows.append((to_bytes(r["image_bytes"]), ans[-1].strip()))
    return rows


def load_eval(path: str):
    """开发 / 测试集 parquet：每行一张图，带 id 和全部参考描述 refs。"""
    df = pd.read_parquet(path)
    return [(str(r["id"]), to_bytes(r["image_bytes"]), json.loads(r["refs"])) for _, r in df.iterrows()]
