# -*- coding: utf-8 -*-
"""q3_train.py - Q3 Bonus：Llama3-Taiwan-8B 的 4-bit QLoRA 微调

与 Q1 的 Qwen3-4B 训练流程保持一致（同一份 train.json、同一套 LoRA 超参、
同一 ppl.py 评测），差异仅在于 prompt 使用 Llama-3 自带的 chat template。

用法：
    python code/script/q3_train.py \
        --model_name_or_path D:/hf/llama3_taiwan_8b \
        --train_file data/train.json \
        --output_dir q3_adapter_checkpoint \
        --num_train_epochs 1 \
        --batch_size 1 \
        --gradient_accumulation_steps 16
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
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

from utils import get_bnb_config

SYSTEM_MSG = (
    "You are a helpful assistant that translates between "
    "Classical Chinese (文言文) and Vernacular Chinese (白话文). "
    "Always output only the translation result without any extra explanation."
)


def build_prompt(tokenizer, instruction: str) -> str:
    """使用 Llama-3 原生 chat template 构造 prompt。"""
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": instruction},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_json_data(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples from {file_path}")
    return data


def format_sample(sample: dict, tokenizer) -> dict:
    return {"text": build_prompt(tokenizer, sample["instruction"]) + sample["output"] + "<|eot_id|>"}


def create_dataset(data: list[dict], tokenizer, max_seq_length: int) -> Dataset:
    formatted = [format_sample(s, tokenizer) for s in data]

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            add_special_tokens=False,
        )

    dataset = Dataset.from_list(formatted)
    return dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )


def get_lora_config(rank: int, alpha: int, dropout: float) -> LoraConfig:
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description="Q3: QLoRA fine-tune Llama3-Taiwan-8B")
    parser.add_argument("--model_name_or_path", type=str, default="D:/hf/llama3_taiwan_8b")
    parser.add_argument("--train_file", type=str, default="data/train.json")
    parser.add_argument("--output_dir", type=str, default="q3_adapter_checkpoint")
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, trust_remote_code=True, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("=" * 60)
    print("Loading Llama3-Taiwan-8B with 4-bit quantization")
    print("=" * 60)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=get_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    # 8GB 显存下若调用 prepare_model_for_kbit_training 会把 lm_head 等 bf16 权重
    # 上采到 fp32（约多占 2.9GB），导致显存溢出到共享内存、单步耗时增至 3 倍；
    # 因此这里手动冻结基座 + 开启梯度检查点，峰值稳定在约 6.1GB。
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model = get_peft_model(model, get_lora_config(args.lora_rank, args.lora_alpha, args.lora_dropout))
    model.print_trainable_parameters()

    train_data = load_json_data(args.train_file)
    train_dataset = create_dataset(train_data, tokenizer, args.max_seq_length)
    print(f"Training dataset size: {len(train_dataset)}")
    print("Sample (first 300 chars):")
    print("-" * 40)
    print(tokenizer.decode(train_dataset[0]["input_ids"])[:300])
    print("-" * 40)

    steps_per_epoch = math.ceil(
        len(train_dataset) / args.batch_size / args.gradient_accumulation_steps
    )
    total_steps = steps_per_epoch * args.num_train_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    print(f"Total steps: {total_steps}, warmup: {warmup_steps}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, warmup_steps),
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        seed=args.seed,
        bf16=True,
        report_to="none",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    print("=" * 60)
    print(f"Starting training ({args.num_train_epochs} epoch)")
    print("=" * 60)
    trainer.train()

    print(f"Saving LoRA adapter to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Training complete!")


if __name__ == "__main__":
    main()
