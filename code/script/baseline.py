"""
baseline.py - Q2 推理策略对比：在未微调的 Qwen3-4B 基座上做 zero-shot / few-shot 实验

用法：
    python code/script/baseline.py \
        --model_name_or_path Qwen/Qwen3-4B \
        --input_file data/public_test.json \
        --output_dir . \
        --num_shots 3

输出：
    baseline_zero_shot_output.json   # {"id","output"} 列表
    baseline_few_shot_output.json    # {"id","output"} 列表
    baseline_results.json            # 两种策略的 PPL 汇总
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import get_prompt, get_bnb_config
from ppl import compute_sentence_ppl

SYSTEM_MSG = (
    "You are a helpful assistant that translates between "
    "Classical Chinese (文言文) and Vernacular Chinese (白话文). "
    "Always output only the translation result without any extra explanation."
)

SPECIAL_TOKENS = [
    "<|im_end|>", "<|im_start|>", "<|endoftext|>",
    "</s>", "<s>", "<|end_of_text|>",
    "<|assistant|>", "<|user|>", "<|system|>",
]


def clean_output(text: str) -> str:
    for tok in SPECIAL_TOKENS:
        text = text.replace(tok, "")
    lines = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
    return "\n".join(lines)


def build_few_shot_prompt(instruction: str, demos: list[dict]) -> str:
    """system + k 组 (user, assistant) 示例 + 目标 user，末尾进入 assistant。"""
    parts = [f"<|im_start|>system\n{SYSTEM_MSG}<|im_end|>\n"]
    for d in demos:
        parts.append(f"<|im_start|>user\n{d['instruction']}<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{d['output']}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{instruction}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def select_demos(train_file: str, num_shots: int, seed: int = 42) -> list[dict]:
    """
    示例筛选策略：
      1. 按指令方向（翻译成文言文 / 翻译成白话文）分组，保证示例覆盖双向；
      2. 只保留译文长度 <= 40 字的样本，控制 prompt 长度；
      3. 固定随机种子打乱后按方向轮流抽取，避免示例过于集中。
    """
    with open(train_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    pools = {}
    for s in data:
        ins, out = s.get("instruction", ""), s.get("output", "")
        if not ins or not out or len(out) > 40:
            continue
        key = ins.split("\n")[0].strip()
        pools.setdefault(key, []).append(s)

    rng = torch.Generator().manual_seed(seed)
    for k in pools:
        idx = torch.randperm(len(pools[k]), generator=rng).tolist()
        pools[k] = [pools[k][i] for i in idx]

    order = sorted(pools.keys())
    demos, ptr = [], {k: 0 for k in order}
    while len(demos) < num_shots:
        for k in order:
            if len(demos) >= num_shots:
                break
            if ptr[k] < len(pools[k]):
                demos.append(pools[k][ptr[k]])
                ptr[k] += 1
        else:
            if all(ptr[k] >= len(pools[k]) for k in order):
                break
    return demos


def load_model(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=get_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True,
        max_length=2048 - max_new_tokens,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_ids = out[0][inputs["input_ids"].shape[1]:]
    return clean_output(tokenizer.decode(new_ids, skip_special_tokens=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen3-4B")
    ap.add_argument("--input_file", default="data/public_test.json")
    ap.add_argument("--train_file", default="data/train.json")
    ap.add_argument("--output_dir", default=".")
    ap.add_argument("--num_shots", type=int, default=3)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--gen_samples", type=int, default=40,
                    help="仅对前 N 条做生成（定性对比），PPL 始终覆盖全量测试集")
    ap.add_argument("--max_length", type=int, default=1024)
    args = ap.parse_args()

    model, tokenizer = load_model(args.model_name_or_path)
    with open(args.input_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    demos = select_demos(args.train_file, args.num_shots)
    print(f"Selected {len(demos)} few-shot demos:")
    for d in demos:
        print("  -", d["instruction"].split("\n")[0], "|", d["output"][:30])

    summary = {
        "model": args.model_name_or_path,
        "adapter": None,
        "num_shots": args.num_shots,
        "test_file": args.input_file,
    }

    for mode in ["zero_shot", "few_shot"]:
        print(f"\n{'='*60}\nMode: {mode}\n{'='*60}")
        results, ppls, total_loss, total_tokens = [], [], 0.0, 0

        for idx, s in enumerate(tqdm(test_data, desc=mode, unit="sample")):
            ins, gold = s["instruction"], s.get("output", "")
            prompt = get_prompt(ins) if mode == "zero_shot" else build_few_shot_prompt(ins, demos)

            # 1) PPL：全量 250 条，衡量该 prompt 条件下参考译文的困惑度
            if gold:
                ppl, n = compute_sentence_ppl(
                    model, tokenizer, ins, gold, args.max_length, prompt=prompt
                )
                if n > 0 and ppl != float("inf"):
                    total_loss += math.log(ppl) * n
                    total_tokens += n
                    ppls.append((s["id"], ppl))

            # 2) 生成：只在前 gen_samples 条上做，用于定性对比输出质量
            if args.gen_samples > 0 and idx < args.gen_samples:
                results.append({"id": s["id"],
                                "output": generate(model, tokenizer, prompt, args.max_new_tokens)})

        overall = math.exp(total_loss / total_tokens) if total_tokens else float("inf")
        avg = sum(p for _, p in ppls) / len(ppls) if ppls else float("inf")

        out_path = os.path.join(args.output_dir, f"baseline_{mode}_output.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        summary[mode] = {
            "num_samples": len(results),
            "valid_samples": len(ppls),
            "total_output_tokens": total_tokens,
            "overall_ppl": round(overall, 4),
            "average_ppl": round(avg, 4),
            "per_sample_ppl": [round(p, 4) for _, p in ppls],
        }
        print(f"{mode}: overall PPL = {overall:.4f}, avg PPL = {avg:.4f}")

    with open(os.path.join(args.output_dir, "baseline_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nSaved baseline_results.json")


if __name__ == "__main__":
    main()
