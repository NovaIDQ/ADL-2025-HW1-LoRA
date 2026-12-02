# -*- coding: utf-8 -*-
"""q3_eval.py - Q3 Bonus：评测 Llama3-Taiwan-8B + LoRA 的 public_test PPL 与生成质量

与 Q1 使用完全相同的 ppl.py 计算逻辑（compute_sentence_ppl），
prompt 换成本模型的 chat template。

用法：
    python code/script/q3_eval.py \
        --model_name_or_path D:/hf/llama3_taiwan_8b \
        --adapter_path q3_adapter_checkpoint \
        --test_file data/public_test.json \
        --output q3_result.json
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from utils import get_bnb_config
from ppl import compute_sentence_ppl

SYSTEM_MSG = (
    "You are a helpful assistant that translates between "
    "Classical Chinese (文言文) and Vernacular Chinese (白话文). "
    "Always output only the translation result without any extra explanation."
)

SPECIAL_TOKENS = [
    "<|eot_id|>", "<|begin_of_text|>", "<|end_of_text|>",
    "<|start_header_id|>", "<|end_header_id|>",
    "<|im_end|>", "<|im_start|>", "</s>", "<s>",
]


def clean_output(text: str) -> str:
    for tok in SPECIAL_TOKENS:
        text = text.replace(tok, "")
    lines = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
    return "\n".join(lines)


def build_prompt(tokenizer, instruction: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": instruction},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=2048 - max_new_tokens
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
    ap.add_argument("--model_name_or_path", default="D:/hf/llama3_taiwan_8b")
    ap.add_argument("--adapter_path", default="q3_adapter_checkpoint")
    ap.add_argument("--test_file", default="data/public_test.json")
    ap.add_argument("--output", default="q3_result.json")
    ap.add_argument("--gen_output", default="q3_output.json")
    ap.add_argument("--gen_samples", type=int, default=20)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, trust_remote_code=True, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("Loading base model (4-bit)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=get_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    print(f"Loading LoRA adapter from {args.adapter_path}")
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    with open(args.test_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    total_loss, total_tokens = 0.0, 0
    ppl_list, results = [], []
    for idx, s in enumerate(tqdm(test_data, desc="q3", unit="sample")):
        ins, gold = s["instruction"], s.get("output", "")
        prompt = build_prompt(tokenizer, ins)

        if gold:
            ppl, n = compute_sentence_ppl(
                model, tokenizer, ins, gold, args.max_length, prompt=prompt
            )
            if n > 0 and ppl != float("inf"):
                total_loss += math.log(ppl) * n
                total_tokens += n
                ppl_list.append(ppl)

        if args.gen_samples > 0 and idx < args.gen_samples:
            results.append({"id": s["id"],
                            "output": generate(model, tokenizer, prompt, args.max_new_tokens)})

    overall = math.exp(total_loss / total_tokens) if total_tokens else float("inf")
    avg = sum(ppl_list) / len(ppl_list) if ppl_list else float("inf")

    with open(args.gen_output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    srt = sorted(ppl_list)
    result = {
        "model": "yentinglin/Llama-3-Taiwan-8B-Instruct",
        "adapter_path": args.adapter_path,
        "test_file": args.test_file,
        "num_samples": len(test_data),
        "valid_samples": len(ppl_list),
        "total_output_tokens": total_tokens,
        "overall_ppl": round(overall, 4),
        "average_ppl": round(avg, 4),
        "median_ppl": round(statistics.median(ppl_list), 4),
        "p90_ppl": round(srt[int(0.9 * len(srt))], 4),
        "min_ppl": round(srt[0], 4),
        "max_ppl": round(srt[-1], 4),
        "quant": "4-bit NF4 + 双重量化",
        "lora": "8 / 16（q,k,v,o,gate,up,down_proj）",
        "data": "train.json（10000 条，1 epoch）",
        "steps": "625 / 1",
        "bs": "1 / 16（gradient checkpointing）",
        "trainable_params": "20,971,520（0.26%）",
        "per_sample_ppl": [round(p, 4) for p in ppl_list],
        "note": args.note,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Q3 overall PPL = {overall:.4f}, avg = {avg:.4f}")
    print(f"Saved {args.output} and {args.gen_output}")


if __name__ == "__main__":
    main()
