"""
数据准备：把 Flickr8K-CN（M3IT 格式 jsonl，或你已经做好的 MiniMind-V parquet）整理成
1) 训练用 parquet（MiniMind-V 格式：conversations + image_bytes，一条描述一行）
2) 评测用 parquet（一张图一行，带全部参考描述 refs）
3) 数据规模实验用的训练子集（如 700 / 2000 / 全量）

关键设计（面试会问）：
- 按"图片"切分 train/dev/test，而不是按"描述"切。同一张图的 5 条描述如果分散到训练和测试，
  就是数据泄漏，测试分数会虚高。
- 用图片字节的 md5 去重、合并同图的多条描述作为多参考（CIDEr 多参考更稳定）。

用法：
  # 输入是 M3IT 的 jsonl（字段 image_base64_str / outputs）
  python data/prepare_data.py --inputs /path/flickr8k-cn/*.jsonl --out_dir data/out
  # 输入是你之前做好的 MiniMind-V parquet（可以给多个，会合并后重新切分）
  python data/prepare_data.py --inputs train.parquet dev.parquet test.parquet --out_dir data/out
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import os
import random
from collections import OrderedDict

import pandas as pd

PROMPT = "<image>\n请用一句话描述这张图片。"


def _iter_records(path):
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
        for _, row in df.iterrows():
            img = row["image_bytes"]
            if not isinstance(img, (bytes, bytearray)):  # 列表/数组形式：取第一张
                img = img[0]
            conv = row["conversations"]
            conv = json.loads(conv) if isinstance(conv, str) else list(conv)
            ans = [c["content"] for c in conv if c.get("role") == "assistant"]
            if ans:
                yield bytes(img), ans[-1].strip()
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                imgs = r.get("image_base64_str") or r.get("image_str") or r.get("images") or []
                if isinstance(imgs, str):
                    imgs = [imgs]
                out = r.get("outputs") or r.get("output") or r.get("caption")
                if imgs and out:
                    yield base64.b64decode(imgs[0]), str(out).strip()


def write_parquet(df, path, row_group_size=256):
    """用 pyarrow 直接写 parquet，并保证每个 row group 都非空。
    pandas 3 + 新版 pyarrow 写出的文件可能带一个 0 行的 row group，
    datasets 3.6 读取时会报 "BatchSize must be greater than 0, got 0"。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(df, preserve_index=False).combine_chunks()
    pq.write_table(table, path, row_group_size=row_group_size)
    md = pq.ParquetFile(path).metadata
    sizes = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
    assert sizes and min(sizes) > 0 and sum(sizes) == len(df), f"{path} 的 row group 异常：{sizes}"


def _readable(b: bytes) -> bool:
    try:
        from PIL import Image
        import io

        Image.open(io.BytesIO(b)).verify()
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out_dir", default="data/out")
    ap.add_argument("--n_dev", type=int, default=150, help="开发集图片数")
    ap.add_argument("--n_test", type=int, default=150, help="测试集图片数")
    ap.add_argument("--train_sizes", default="700,2000,all", help="数据规模实验的训练集大小（按描述条数）")
    ap.add_argument("--image_bytes_as_list", action="store_true", help="你的 MiniMind-V 版本要求 image_bytes 是列表时打开")
    ap.add_argument("--split_by_file", action="store_true",
                    help="按文件名里的 train/val/test 使用数据集官方划分（M3IT 的 flickr8k-cn 就是 6000/1000/1000），不再随机切分")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    paths = sorted(p for pat in a.inputs for p in glob.glob(pat))
    if not paths:
        raise SystemExit(f"找不到输入文件：{a.inputs}")

    def split_of(path):
        name = os.path.basename(path).lower()
        if "test" in name:
            return "test"
        if "val" in name or "dev" in name:
            return "dev"
        return "train"

    groups: "OrderedDict[str, dict]" = OrderedDict()
    n_raw = n_bad = 0
    for p in paths:
        for img, cap in _iter_records(p):
            n_raw += 1
            h = hashlib.md5(img).hexdigest()
            if h not in groups:
                if not _readable(img):
                    n_bad += 1
                    continue
                groups[h] = {"image": img, "refs": [], "splits": set()}
            groups[h]["splits"].add(split_of(p))
            if cap and cap not in groups[h]["refs"]:
                groups[h]["refs"].append(cap)
    ids = list(groups)
    rng = random.Random(a.seed)
    if a.split_by_file:
        # 官方划分；同一张图如果同时出现在测试/开发和训练文件里，只留在测试/开发（防泄漏）
        test_ids = [i for i in ids if "test" in groups[i]["splits"]]
        dev_ids = [i for i in ids if "dev" in groups[i]["splits"] and i not in set(test_ids)]
        held = set(test_ids) | set(dev_ids)
        train_ids = [i for i in ids if i not in held]
        n_leak = sum(1 for i in held if "train" in groups[i]["splits"])
        rng.shuffle(train_ids)
        print(f"按文件官方划分；训练文件里与开发/测试重复、已剔除的图片 {n_leak} 张")
    else:
        rng.shuffle(ids)
        test_ids, dev_ids = ids[: a.n_test], ids[a.n_test : a.n_test + a.n_dev]
        train_ids = ids[a.n_test + a.n_dev :]
    print(f"原始记录 {n_raw} 条，坏图 {n_bad}，去重后图片 {len(ids)} 张；train/dev/test 图片 = {len(train_ids)}/{len(dev_ids)}/{len(test_ids)}")

    os.makedirs(a.out_dir, exist_ok=True)

    def img_field(b):
        return [b] if a.image_bytes_as_list else b

    def conv(cap):
        return json.dumps([{"role": "user", "content": PROMPT}, {"role": "assistant", "content": cap}], ensure_ascii=False)

    # 训练集：一条描述一行
    rows = [(i, c) for i in train_ids for c in groups[i]["refs"]]
    random.Random(a.seed).shuffle(rows)
    for size in a.train_sizes.split(","):
        sub = rows if size == "all" else rows[: int(size)]
        df = pd.DataFrame({"conversations": [conv(c) for _, c in sub], "image_bytes": [img_field(groups[i]["image"]) for i, _ in sub]})
        name = f"train_{size}.parquet"
        write_parquet(df, os.path.join(a.out_dir, name))
        print(f"写出 {name}: {len(df)} 条")

    # 开发 / 测试集：一张图一行，带全部参考描述
    for split, sids in (("dev", dev_ids), ("test", test_ids)):
        df = pd.DataFrame({
            "id": sids,
            "image_bytes": [groups[i]["image"] for i in sids],
            "refs": [json.dumps(groups[i]["refs"], ensure_ascii=False) for i in sids],
        })
        write_parquet(df, os.path.join(a.out_dir, f"{split}_eval.parquet"))
        avg = sum(len(groups[i]["refs"]) for i in sids) / max(1, len(sids))
        print(f"写出 {split}_eval.parquet: {len(df)} 张图，平均每张 {avg:.1f} 条参考")

    # 训练集参考描述（GRPO 用它建 CIDEr 的 IDF，以及给训练图算奖励）
    df = pd.DataFrame({
        "id": train_ids,
        "image_bytes": [groups[i]["image"] for i in train_ids],
        "refs": [json.dumps(groups[i]["refs"], ensure_ascii=False) for i in train_ids],
    })
    write_parquet(df, os.path.join(a.out_dir, "train_eval.parquet"))
    print("写出 train_eval.parquet（GRPO 用）")


if __name__ == "__main__":
    main()
