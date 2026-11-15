"""
面试演示页：上传一张图，同时看到"原始权重 / SFT / GRPO"三个模型的描述。

  pip install gradio
  python demo/app.py --minimind_dir /root/minimind-v \
      --weights 原始=/root/minimind-v/out/sft_vlm_768.pth SFT=results/weights/freeze1.pth GRPO=results/weights/grpo_vlm_768.pth
然后浏览器打开终端里打印的地址（AutoDL 上用"自定义服务"映射端口 6006）。
"""
from __future__ import annotations

import argparse
import io
import os
import sys

import gradio as gr
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mm_adapter as mm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimind_dir", required=True)
    ap.add_argument("--weights", nargs="+", required=True, help="名字=路径")
    ap.add_argument("--port", type=int, default=6006)
    a = ap.parse_args()

    models = {}
    for item in a.weights:
        name, path = item.split("=", 1)
        cfg = mm.MMConfig(minimind_dir=a.minimind_dir, weight_path=path)
        m, tok, pre = mm.load_model(cfg)
        models[name] = (m.eval(), tok, pre, cfg.device)

    def run(image, prompt):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG")
        outs = []
        for m, tok, pre, dev in models.values():
            with torch.no_grad():
                outs.append(mm.caption(m, tok, pre, buf.getvalue(), prompt=prompt, device=dev, do_sample=False))
        return outs

    with gr.Blocks(title="MiniMind-V 中文图像描述对比") as ui:
        gr.Markdown("## MiniMind-V 中文图像描述：不同训练阶段对比（贪心解码）")
        with gr.Row():
            img = gr.Image(type="pil", label="上传图片")
            with gr.Column():
                prompt = gr.Textbox(value=mm.DEFAULT_PROMPT, label="提示词")
                btn = gr.Button("生成")
                boxes = [gr.Textbox(label=n) for n in models]
        btn.click(run, [img, prompt], boxes)
    ui.launch(server_name="0.0.0.0", server_port=a.port)


if __name__ == "__main__":
    main()
