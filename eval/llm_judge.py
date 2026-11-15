"""
大模型裁判（LLM-as-a-judge）：让一个更强的中文大模型对照参考描述给生成结果打 1-5 分。

任何兼容 OpenAI 接口的服务都能用（DeepSeek、通义千问、Kimi 等），只需设置三个环境变量：
  export JUDGE_BASE_URL=https://api.deepseek.com/v1
  export JUDGE_API_KEY=sk-...
  export JUDGE_MODEL=deepseek-chat

  python eval/llm_judge.py --refs data/out/test_eval.parquet --preds results/preds/freeze1.jsonl --out results/judge/freeze1.jsonl

为减少裁判偏差做了三件事（面试可讲）：
1. temperature=0，评分标准写死在提示词里；
2. 只给参考描述和候选描述，不告诉它是哪个方案生成的（盲评）；
3. 要求先给理由再给分，并用 JSON 输出，解析失败自动重试。
注意它看不到图片，只能对照参考描述打分——这是它的局限，也是你要做人机一致性检验的原因。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request

import pandas as pd
from tqdm import tqdm

RUBRIC = """你是图像描述质量评审员。下面给出同一张图片的若干条人工参考描述，以及一条待评描述。
请只根据参考描述判断待评描述的质量，按以下标准打 1-5 分：
5 分：主体、动作、数量、场景都与参考一致，没有错误信息；
4 分：基本正确，遗漏一个次要细节；
3 分：主体正确，但动作、数量或场景有一处错误或明显遗漏；
2 分：只说对了部分主体，有多处错误；
1 分：与图片内容基本无关，或语句不通。
另外标注主要错误类型，从 [无, 主体错误, 动作错误, 数量错误, 场景错误, 细节遗漏, 语句问题] 中选一个。

参考描述：
{refs}

待评描述：{cand}

只输出 JSON：{{"reason": "一句话理由", "error_type": "...", "score": 整数}}"""


def call(prompt: str, retries: int = 4) -> dict:
    url = os.environ["JUDGE_BASE_URL"].rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": os.environ["JUDGE_MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['JUDGE_API_KEY']}",
    })
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                text = json.loads(r.read())["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", text, re.S)
            obj = json.loads(m.group(0))
            obj["score"] = int(obj["score"])
            assert 1 <= obj["score"] <= 5
            return obj
        except Exception as e:  # 网络错误或格式不对：退避重试
            last = e
            time.sleep(2 ** i)
    raise RuntimeError(f"裁判调用失败：{last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = pd.read_parquet(a.refs)
    refs = {str(r["id"]): json.loads(r["refs"]) for _, r in df.iterrows()}
    preds = [json.loads(l) for l in open(a.preds, encoding="utf-8") if l.strip()]
    done = set()
    if os.path.exists(a.out):  # 断点续跑
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as f:
        for p in tqdm(preds):
            k = str(p["id"])
            if k in done or k not in refs:
                continue
            r = call(RUBRIC.format(refs="\n".join(f"- {x}" for x in refs[k]), cand=p["caption"]))
            f.write(json.dumps({"id": k, "score": r["score"], "error_type": r.get("error_type", ""), "reason": r.get("reason", "")}, ensure_ascii=False) + "\n")
            f.flush()
    print("写出", a.out)


if __name__ == "__main__":
    main()
