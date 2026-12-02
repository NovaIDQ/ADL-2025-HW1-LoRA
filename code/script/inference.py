"""
inference.py - 使用训练好的 LoRA 适配器进行文言文↔白话文互译推理

用法：
    python code/script/inference.py \
        --model_name_or_path Qwen/Qwen3-4B \
        --adapter_path adapter_checkpoint \
        --input_file data/public_test.json \
        --output_file output.json \
        --max_new_tokens 256 \
        --temperature 0.7 \
        --batch_size 8
"""

import argparse
import json
import os
import sys
from pathlib import Path
from tqdm import tqdm

# 从项目根目录导入 utils
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from utils import get_prompt, get_bnb_config


def load_input_data(input_file: str) -> list[dict]:
    """加载输入数据，支持两种格式：
    1. [{"id": "...", "instruction": "..."}, ...]  (测试集格式)
    2. [{"id": "...", "instruction": "...", "output": "..."}, ...]  (训练集格式)
    """
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} input samples from {input_file}")
    return data


def load_model_and_tokenizer(
    model_name_or_path: str,
    adapter_path: str,
    use_4bit: bool = True,
):
    """加载基座模型 + LoRA 适配器。"""
    print(f"Loading tokenizer from {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 推理时用 left padding

    print(f"Loading base model from {model_name_or_path}")
    if use_4bit:
        bnb_config = get_bnb_config()
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            dtype=torch.bfloat16 if _bf16_available() else torch.float16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map="auto",
            trust_remote_code=True,
            dtype=torch.bfloat16 if _bf16_available() else torch.float16,
        )

    print(f"Loading LoRA adapter from {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model, tokenizer


def _bf16_available() -> bool:
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability()
    return cap[0] >= 8


def clean_output(text: str, prompt: str) -> str:
    """
    清理模型输出，只保留翻译结果。
    - 去除 prompt 部分
    - 去除特殊 token（<|im_end|>, <|endoftext|>, <s>, </s> 等）
    - 去除多余空白
    """
    # 去除 prompt 前缀
    if text.startswith(prompt):
        text = text[len(prompt):]

    # 去除所有特殊 token
    special_tokens = [
        "<|im_end|>",
        "<|im_start|>",
        "<|endoftext|>",
        "</s>",
        "<s>",
        "<|end_of_text|>",
        "<|assistant|>",
        "<|user|>",
        "<|system|>",
    ]
    for token in special_tokens:
        text = text.replace(token, "")

    # 去除首尾空白
    text = text.strip()

    # 清理多余空行
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    text = "\n".join(lines)

    return text


def generate_single(
    model,
    tokenizer,
    instruction: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> str:
    """单条样本推理。"""
    prompt = get_prompt(instruction)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048 - max_new_tokens,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            do_sample=do_sample,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # 只取新生成的 token
    input_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[0][input_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    # 清理输出
    result = clean_output(generated_text, "")

    return result


def main():
    parser = argparse.ArgumentParser(description="Inference with LoRA adapter")
    parser.add_argument(
        "--model_name_or_path", type=str, default="Qwen/Qwen3-4B",
        help="Path or name of the base model",
    )
    parser.add_argument(
        "--adapter_path", type=str, default="adapter_checkpoint",
        help="Path to LoRA adapter checkpoint",
    )
    parser.add_argument(
        "--input_file", type=str, default="data/public_test.json",
        help="Path to input JSON file",
    )
    parser.add_argument(
        "--output_file", type=str, default="output.json",
        help="Path to output JSON file",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=256,
        help="Maximum number of new tokens to generate",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_p", type=float, default=0.9,
        help="Top-p sampling parameter",
    )
    parser.add_argument(
        "--do_sample", action="store_true", default=False,
        help="Use sampling (default: greedy decoding)",
    )
    parser.add_argument(
        "--no_4bit", action="store_true", default=False,
        help="Disable 4-bit quantization (use full precision)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Batch size for inference (currently only batch_size=1 supported)",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 加载模型和 tokenizer
    # ------------------------------------------------------------------
    print(f"{'='*60}")
    print("Loading model and tokenizer...")
    print(f"{'='*60}")
    model, tokenizer = load_model_and_tokenizer(
        args.model_name_or_path,
        args.adapter_path,
        use_4bit=not args.no_4bit,
    )
    print("Model loaded successfully!")

    # ------------------------------------------------------------------
    # 加载输入数据
    # ------------------------------------------------------------------
    input_data = load_input_data(args.input_file)

    # ------------------------------------------------------------------
    # 逐条推理
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Generating {len(input_data)} predictions...")
    print(f"{'='*60}")

    results = []
    for sample in tqdm(input_data, desc="Inference", unit="sample"):
        sample_id = sample.get("id", "")
        instruction = sample.get("instruction", "")

        if not instruction:
            # 兼容只有 input 字段的格式
            instruction = sample.get("input", "")

        output = generate_single(
            model=model,
            tokenizer=tokenizer,
            instruction=instruction,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=args.do_sample,
        )

        results.append({
            "id": sample_id,
            "output": output,
        })

    # ------------------------------------------------------------------
    # 保存输出
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Saved {len(results)} predictions to {args.output_file}")
    print(f"{'='*60}")

    # 打印几个样例
    print("\nSample predictions:")
    print("-" * 60)
    for i, (inp, res) in enumerate(zip(input_data[:3], results[:3])):
        print(f"\n[{i+1}] id={res['id']}")
        print(f"  Input: {inp.get('instruction', inp.get('input', ''))[:80]}...")
        print(f"  Output: {res['output'][:80]}...")
    print("-" * 60)


if __name__ == "__main__":
    main()
