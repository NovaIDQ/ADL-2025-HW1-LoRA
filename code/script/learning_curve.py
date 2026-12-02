"""
learning_curve.py - 在训练过程中保存的各个 checkpoint 上评估 public_test 的 PPL，
用于绘制「PPL 随训练步数变化」的学习曲线。

用法：
    python code/script/learning_curve.py --output learning_curve.json
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from ppl import load_model_and_tokenizer, load_test_data, compute_sentence_ppl

CKPTS = [
    ("base", None),
    ("step-500", "adapter_checkpoint/checkpoint-500"),
    ("step-1000", "adapter_checkpoint/checkpoint-1000"),
    ("step-1250", "adapter_checkpoint"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen3-4B")
    ap.add_argument("--test_file", default="data/public_test.json")
    ap.add_argument("--output", default="learning_curve.json")
    args = ap.parse_args()

    data = load_test_data(args.test_file)
    base_dir = str(project_root)

    results = []
    for label, adapter in CKPTS:
        adapter_path = None if adapter is None else os.path.join(base_dir, adapter)
        if adapter_path and not os.path.exists(adapter_path):
            print(f"skip {label}: {adapter_path} not found")
            continue

        print(f"\n=== {label} ===", flush=True)
        model, tokenizer = load_model_and_tokenizer(
            args.model_name_or_path, adapter_path, use_4bit=True
        )
        total_loss, total_tokens, ppls = 0.0, 0, []
        for s in data:
            ins, out = s.get("instruction", ""), s.get("output", "")
            if not ins or not out:
                continue
            ppl, n = compute_sentence_ppl(model, tokenizer, ins, out, 1024)
            if n > 0 and ppl != float("inf"):
                total_loss += math.log(ppl) * n
                total_tokens += n
                ppls.append(ppl)

        overall = math.exp(total_loss / total_tokens)
        results.append({
            "label": label,
            "adapter": adapter,
            "valid_samples": len(ppls),
            "total_output_tokens": total_tokens,
            "overall_ppl": round(overall, 4),
            "average_ppl": round(sum(ppls) / len(ppls), 4),
            "median_ppl": round(sorted(ppls)[len(ppls) // 2], 4),
        })
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)

        del model
        torch.cuda.empty_cache()

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("saved", args.output)


if __name__ == "__main__":
    main()
