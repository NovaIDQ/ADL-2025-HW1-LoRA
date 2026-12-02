"""
train.py - LoRA指令微调 Qwen3-4B 进行文言文↔白话文互译

使用 QLoRA (4-bit量化 + LoRA) 在消费级GPU上微调 Qwen3-4B。

用法：
    python code/script/train.py \
        --model_name_or_path Qwen/Qwen3-4B \
        --train_file data/train.json \
        --output_dir adapter_checkpoint \
        --num_train_epochs 3 \
        --batch_size 4 \
        --learning_rate 2e-4 \
        --lora_rank 8 \
        --lora_alpha 16 \
        --max_seq_length 512
"""

import argparse
import json
import os
import sys
from pathlib import Path

# 从项目根目录导入 utils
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
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

from utils import get_prompt, get_bnb_config


def load_json_data(file_path: str) -> list[dict]:
    """加载训练/测试数据（JSON数组格式）。"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples from {file_path}")
    return data


def format_sample(sample: dict) -> dict:
    """
    将单条样本格式化为模型输入输出。
    使用 ChatML 格式，在 assistant 部分后添加 EOS token。
    """
    prompt = get_prompt(sample["instruction"])
    # Qwen3 的 EOS token 是 <|im_end|>
    full_text = prompt + sample["output"] + "<|im_end|>"
    return {"text": full_text}


def create_dataset(data: list[dict], tokenizer, max_seq_length: int) -> Dataset:
    """从JSON数据创建HuggingFace Dataset，并直接tokenize。"""
    formatted = [format_sample(s) for s in data]

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )

    dataset = Dataset.from_list(formatted)
    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )
    return tokenized


def get_lora_config(rank: int, alpha: int, dropout: float) -> LoraConfig:
    """
    创建 LoRA 配置。
    针对 Qwen3，target_modules 包括 q_proj, k_proj, v_proj, o_proj 等。
    """
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen3-4B for translation")
    parser.add_argument(
        "--model_name_or_path", type=str, default="Qwen/Qwen3-4B",
        help="Path or name of the base model",
    )
    parser.add_argument(
        "--train_file", type=str, default="data/train.json",
        help="Path to training JSON file",
    )
    parser.add_argument(
        "--output_dir", type=str, default="adapter_checkpoint",
        help="Directory to save LoRA adapter checkpoint",
    )
    parser.add_argument(
        "--num_train_epochs", type=int, default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Per-device training batch size",
    )
    parser.add_argument(
        "--gradient_accumulation_steps", type=int, default=4,
        help="Number of gradient accumulation steps",
    )
    parser.add_argument(
        "--learning_rate", type=float, default=2e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--lora_rank", type=int, default=8,
        help="LoRA rank (r)",
    )
    parser.add_argument(
        "--lora_alpha", type=int, default=16,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora_dropout", type=float, default=0.05,
        help="LoRA dropout probability",
    )
    parser.add_argument(
        "--max_seq_length", type=int, default=512,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--warmup_ratio", type=float, default=0.03,
        help="Warmup ratio",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.01,
        help="Weight decay",
    )
    parser.add_argument(
        "--logging_steps", type=int, default=10,
        help="Logging steps",
    )
    parser.add_argument(
        "--save_steps", type=int, default=200,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--fp16", action="store_true",
        help="Use fp16 training (default: auto-detect bf16/fp16)",
    )
    parser.add_argument(
        "--bf16", action="store_true",
        help="Use bf16 training",
    )
    parser.add_argument(
        "--resume_from_checkpoint", type=str, default=None,
        help="Resume training from a LoRA checkpoint path",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 确定精度
    # ------------------------------------------------------------------
    use_bf16 = args.bf16
    use_fp16 = args.fp16
    if not use_bf16 and not use_fp16:
        # 自动检测
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            if cap[0] >= 8:
                use_bf16 = True
                print("Auto-detected: using bf16 (Ampere or newer GPU)")
            else:
                use_fp16 = True
                print("Auto-detected: using fp16 (pre-Ampere GPU)")
        else:
            use_fp16 = True
            print("No GPU detected: defaulting to fp16 (will likely fail)")

    # ------------------------------------------------------------------
    # 加载 tokenizer
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Loading tokenizer from {args.model_name_or_path}")
    print(f"{'='*60}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )
    # Qwen3 使用 <|endoftext|> 作为 pad token 或使用 eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ------------------------------------------------------------------
    # 加载模型（4-bit 量化）
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Loading model with 4-bit quantization")
    print(f"{'='*60}")
    bnb_config = get_bnb_config()

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    # 为 k-bit 训练准备模型
    model = prepare_model_for_kbit_training(model)

    # ------------------------------------------------------------------
    # 如果指定了 resume，加载已有的 LoRA 权重
    # ------------------------------------------------------------------
    if args.resume_from_checkpoint:
        print(f"\nResuming from LoRA checkpoint: {args.resume_from_checkpoint}")
        model = PeftModel.from_pretrained(model, args.resume_from_checkpoint, is_trainable=True)
        model.print_trainable_parameters()
    else:
        # ------------------------------------------------------------------
        # 配置 LoRA
        # ------------------------------------------------------------------
        lora_config = get_lora_config(args.lora_rank, args.lora_alpha, args.lora_dropout)
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # 加载训练数据
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Loading training data from {args.train_file}")
    print(f"{'='*60}")
    train_data_raw = load_json_data(args.train_file)
    train_dataset = create_dataset(train_data_raw, tokenizer, args.max_seq_length)
    print(f"Training dataset size: {len(train_dataset)}")

    # 打印一条样本
    print(f"\nSample tokenized input (first 50 tokens):")
    print("-" * 40)
    sample_ids = train_dataset[0]["input_ids"][:50]
    print(tokenizer.decode(sample_ids))
    print("-" * 40)

    # ------------------------------------------------------------------
    # 训练参数
    # ------------------------------------------------------------------
    # 计算 warmup_steps
    import math
    steps_per_epoch = math.ceil(len(train_dataset) / args.batch_size / args.gradient_accumulation_steps)
    total_steps = steps_per_epoch * args.num_train_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    print(f"Total training steps: {total_steps}, Warmup steps: {warmup_steps}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        seed=args.seed,
        bf16=use_bf16,
        fp16=use_fp16,
        report_to="none",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )

    # ------------------------------------------------------------------
    # 使用 Trainer 进行监督微调
    # ------------------------------------------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    # ------------------------------------------------------------------
    # 开始训练
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Starting training for {args.num_train_epochs} epochs")
    print(f"{'='*60}")
    trainer.train()

    # ------------------------------------------------------------------
    # 保存 LoRA 适配器
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Saving LoRA adapter to {args.output_dir}")
    print(f"{'='*60}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # 验证保存的文件
    saved_files = os.listdir(args.output_dir)
    print(f"Files in output dir: {saved_files}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
