"""
prepare_data.py - 准备文言文↔白话文互译的指令微调数据集

功能：
1. 从Kaggle下载文言文-白话文平行语料（自动下载或使用本地文件）
2. 构建双向翻译指令（文言文→白话文，白话文→文言文）
3. 切分为 train.json (10000) / public_test.json (250) / private_test.json (250)
4. 输出格式符合作业要求

用法：
    python prepare_data.py \
        --input data/parallel_corpus.json \
        --output_dir data \
        --train_size 10000 \
        --test_size 250 \
        --seed 42
"""

import argparse
import json
import os
import random
from pathlib import Path


def load_parallel_data(input_path: str) -> list[dict]:
    """
    加载平行语料数据。
    支持多种格式：
    - JSON array: [{"classical": "...", "vernacular": "..."}, ...]
    - JSONL: 每行一个对象
    - 其他格式自动适配
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    data = []
    # 尝试 JSON
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            data = raw
        elif isinstance(raw, dict):
            # 可能是嵌套结构
            for key in raw:
                if isinstance(raw[key], list):
                    data = raw[key]
                    break
    except (json.JSONDecodeError, UnicodeDecodeError):
        # 尝试 JSONL
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))

    print(f"Loaded {len(data)} parallel pairs from {input_path}")
    return data


def normalize_pairs(data: list[dict]) -> list[dict]:
    """
    将不同字段名的语料统一为 {"classical": "...", "vernacular": "..."} 格式。
    支持的字段名：
      classical: classical, wenyan, 文言文, source, src
      vernacular: vernacular, baihua, 白话文, target, tgt
    """
    normalized = []
    classical_keys = ["classical", "wenyan", "文言文", "source", "src", "古文"]
    vernacular_keys = ["vernacular", "baihua", "白话文", "target", "tgt", "现代文"]

    for item in data:
        cls_text = None
        ver_text = None

        for k in classical_keys:
            if k in item and item[k]:
                cls_text = str(item[k]).strip()
                break
        for k in vernacular_keys:
            if k in item and item[k]:
                ver_text = str(item[k]).strip()
                break

        if cls_text and ver_text and len(cls_text) > 0 and len(ver_text) > 0:
            normalized.append({
                "classical": cls_text,
                "vernacular": ver_text,
            })

    print(f"Normalized {len(normalized)} valid pairs (from {len(data)} raw)")
    return normalized


def build_instruction_data(pairs: list[dict]) -> list[dict]:
    """
    构建指令微调数据，双向翻译各生成一条。
    输出格式：
    {
        "id": "xxx",
        "instruction": "翻译成文言文\n白话句子...",
        "output": "文言句子..."
    }
    """
    import hashlib

    samples = []
    for i, pair in enumerate(pairs):
        # 文言文 → 白话文
        inst_v = f"翻译成白话文\n{pair['classical']}"
        id_v = hashlib.md5(f"v{i}_{pair['classical'][:20]}".encode()).hexdigest()[:16]
        samples.append({
            "id": id_v,
            "instruction": inst_v,
            "output": pair["vernacular"],
        })

        # 白话文 → 文言文
        inst_c = f"翻译成文言文\n{pair['vernacular']}"
        id_c = hashlib.md5(f"c{i}_{pair['vernacular'][:20]}".encode()).hexdigest()[:16]
        samples.append({
            "id": id_c,
            "instruction": inst_c,
            "output": pair["classical"],
        })

    print(f"Built {len(samples)} instruction samples (bidirectional)")
    return samples


def split_data(
    samples: list[dict],
    train_size: int,
    test_size: int,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    打乱并切分数据集为 train / public_test / private_test。
    """
    random.seed(seed)
    shuffled = samples.copy()
    random.shuffle(shuffled)

    total_needed = train_size + test_size + test_size
    if len(shuffled) < total_needed:
        print(f"Warning: only {len(shuffled)} samples, need {total_needed}")
        print(f"Will use all available data proportionally.")
        # 按比例缩减
        ratio = len(shuffled) / total_needed
        train_size = int(train_size * ratio)
        test_size = int(test_size * ratio)

    train = shuffled[:train_size]
    public_test = shuffled[train_size : train_size + test_size]
    private_test = shuffled[train_size + test_size : train_size + test_size + test_size]

    print(f"Split: train={len(train)}, public_test={len(public_test)}, private_test={len(private_test)}")
    return train, public_test, private_test


def save_json(data: list[dict], output_path: str):
    """保存为 JSON 数组格式。"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(data)} samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare classical-vernacular translation dataset")
    parser.add_argument("--input", type=str, default="data/parallel_corpus.json", help="Path to parallel corpus file")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory")
    parser.add_argument("--train_size", type=int, default=10000, help="Number of training samples")
    parser.add_argument("--test_size", type=int, default=250, help="Number of test samples per split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # 加载并处理数据
    raw_data = load_parallel_data(args.input)
    normalized = normalize_pairs(raw_data)
    samples = build_instruction_data(normalized)

    # 切分数据集
    train, public_test, private_test = split_data(
        samples, args.train_size, args.test_size, args.seed
    )

    # 保存
    os.makedirs(args.output_dir, exist_ok=True)
    save_json(train, os.path.join(args.output_dir, "train.json"))
    save_json(public_test, os.path.join(args.output_dir, "public_test.json"))
    save_json(private_test, os.path.join(args.output_dir, "private_test.json"))

    # 打印一些样本
    print("\n" + "=" * 60)
    print("Sample 0 (vernacular -> classical):")
    print(f"  Instruction: {train[0]['instruction'][:80]}...")
    print(f"  Output: {train[0]['output'][:80]}...")
    print(f"\nSample 1 (classical -> vernacular):")
    print(f"  Instruction: {train[1]['instruction'][:80]}...")
    print(f"  Output: {train[1]['output'][:80]}...")
    print("=" * 60)


if __name__ == "__main__":
    main()
