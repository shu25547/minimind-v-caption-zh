"""
下载 M3IT 里的 Flickr8K-CN 中文图像描述数据（官方划分：训练 6000 / 验证 1000 / 测试 1000，图片以 base64 存在 jsonl 里）。
数据卡：https://huggingface.co/datasets/MMInstruction/M3IT （captioning/flickr8k-cn，约 420MB）

  python data/download_m3it.py --out /root/autodl-tmp/m3it
下载后的文件：<out>/data/captioning/flickr8k-cn/{train,val,test}.jsonl
国内服务器先 export HF_ENDPOINT=https://hf-mirror.com
"""
import argparse
import os

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/root/autodl-tmp/m3it")
ap.add_argument("--subset", default="flickr8k-cn", help="也可以换成 coco-cn（约 2 万张，中文 COCO 描述）")
a = ap.parse_args()
path = snapshot_download("MMInstruction/M3IT", repo_type="dataset", local_dir=a.out,
                         allow_patterns=[f"data/captioning/{a.subset}/*"])
d = os.path.join(path, "data", "captioning", a.subset)
for f in sorted(os.listdir(d)):
    print(f, round(os.path.getsize(os.path.join(d, f)) / 1e6, 1), "MB")
