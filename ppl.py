"""
ppl.py - 计算模型在给定数据集上的 Perplexity

用法：
    python ppl.py \
        --model_name_or_path Qwen/Qwen3-4B \
        --adapter_path adapter_checkpoint \
        --test_file data/public_test.json \
        --output ppl_result.json
"""

import argparse
import json
import math
import sys
from pathlib import Path
from tqdm import tqdm

# 从项目根目录导入 utils
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from utils import get_prompt, get_bnb_config


def load_test_data(file_path: str) -> list[dict]:
    """加载测试数据。"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} test samples from {file_path}")
    return data


def load_model_and_tokenizer(
    model_name_or_path: str,
    adapter_path: str = None,
    use_4bit: bool = True,
):
    """加载模型和 tokenizer。"""
    print(f"Loading tokenizer from {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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

    if adapter_path:
        print(f"Loading LoRA adapter from {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def _bf16_available() -> bool:
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability()
    return cap[0] >= 8


def compute_sentence_ppl(
    model,
    tokenizer,
    instruction: str,
    output: str,
    max_length: int = 1024,
    prompt: str = None,
) -> tuple[float, int]:
    """
    计算单条样本输出部分的 Perplexity。

    思路：
    1. 拼接完整的 prompt + output
    2. 模型推理得到 logits
    3. 只计算 output 部分 token 的交叉熵
    4. 返回 ppl 和 token 数

    Returns:
        (perplexity, num_output_tokens)
    """
    if prompt is None:
        prompt = get_prompt(instruction)
    full_text = prompt + output

    # 编码
    inputs = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).to(model.device)

    # prompt 的 token 数量（用于掩码）
    prompt_ids = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    prompt_len = prompt_ids["input_ids"].shape[1]

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    seq_len = input_ids.shape[1]

    if prompt_len >= seq_len:
        # output 为空或被截断了
        return float("inf"), 0

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

    # Shift logits 和 labels 用于计算 loss
    # 第 i 个位置预测第 i+1 个 token
    shift_logits = logits[..., prompt_len-1:-1, :].contiguous()  # 从 prompt 最后一个 token 开始预测
    shift_labels = input_ids[..., prompt_len:].contiguous()       # output 部分的 token

    # 计算交叉熵损失
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )

    # 平均损失
    num_tokens = loss.numel()
    if num_tokens == 0:
        return float("inf"), 0

    avg_loss = loss.mean().item()
    ppl = math.exp(avg_loss)

    return ppl, num_tokens


def main():
    parser = argparse.ArgumentParser(description="Compute Perplexity on test data")
    parser.add_argument(
        "--model_name_or_path", type=str, default="Qwen/Qwen3-4B",
        help="Path or name of the base model",
    )
    parser.add_argument(
        "--adapter_path", type=str, default="adapter_checkpoint",
        help="Path to LoRA adapter (optional, for base model PPL set to None)",
    )
    parser.add_argument(
        "--test_file", type=str, default="data/public_test.json",
        help="Path to test JSON file",
    )
    parser.add_argument(
        "--output", type=str, default="ppl_result.json",
        help="Path to output result JSON file",
    )
    parser.add_argument(
        "--max_length", type=int, default=1024,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--no_4bit", action="store_true", default=False,
        help="Disable 4-bit quantization",
    )
    args = parser.parse_args()

    # 加载模型
    print(f"{'='*60}")
    print("Loading model...")
    print(f"{'='*60}")
    model, tokenizer = load_model_and_tokenizer(
        args.model_name_or_path,
        args.adapter_path,
        use_4bit=not args.no_4bit,
    )

    # 加载测试数据
    test_data = load_test_data(args.test_file)

    # 逐条计算 PPL
    print(f"\n{'='*60}")
    print(f"Computing PPL for {len(test_data)} samples...")
    print(f"{'='*60}")

    total_loss = 0.0
    total_tokens = 0
    ppl_list = []
    valid_count = 0

    for sample in tqdm(test_data, desc="PPL", unit="sample"):
        instruction = sample.get("instruction", "")
        output = sample.get("output", "")

        if not instruction or not output:
            continue

        ppl, n_tokens = compute_sentence_ppl(
            model, tokenizer, instruction, output, args.max_length
        )

        if n_tokens > 0 and ppl != float("inf"):
            # 使用累积 loss 而不是累积 ppl（数学上更准确）
            total_loss += math.log(ppl) * n_tokens
            total_tokens += n_tokens
            ppl_list.append(ppl)
            valid_count += 1

    # 计算整体 PPL
    if total_tokens > 0:
        overall_ppl = math.exp(total_loss / total_tokens)
    else:
        overall_ppl = float("inf")

    # 平均 PPL（简单平均，仅供参考）
    if ppl_list:
        avg_ppl = sum(ppl_list) / len(ppl_list)
    else:
        avg_ppl = float("inf")

    # 输出结果
    result = {
        "model": args.model_name_or_path,
        "adapter_path": args.adapter_path,
        "test_file": args.test_file,
        "num_samples": len(test_data),
        "valid_samples": valid_count,
        "total_output_tokens": total_tokens,
        "overall_ppl": round(overall_ppl, 4),
        "average_ppl": round(avg_ppl, 4),
        "per_sample_ppl": [round(p, 4) for p in ppl_list],
    }

    # 保存结果
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 打印汇总
    print(f"\n{'='*60}")
    print("PPL Evaluation Result")
    print(f"{'='*60}")
    print(f"Test samples:       {len(test_data)}")
    print(f"Valid samples:      {valid_count}")
    print(f"Total output tokens: {total_tokens}")
    print(f"Overall PPL:        {overall_ppl:.4f}")
    print(f"Average PPL:        {avg_ppl:.4f}")
    print(f"{'='*60}")
    print(f"Result saved to: {args.output}")


if __name__ == "__main__":
    main()
