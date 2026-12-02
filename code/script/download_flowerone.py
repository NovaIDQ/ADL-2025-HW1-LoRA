"""
download_flowerone.py - 从 HuggingFace 下载 flowerone/chinese-classical-corpus 翻译数据
使用流式模式，只取需要的数据量，避免下载全部192万条
"""

import json
import sys
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset


def main():
    # 需要的样本数量：10000 训练 + 250 公开测试 + 250 私有测试 = 10500 条平行语料
    # 每条平行语料生成2条指令（双向），所以需要 10500/2 = 5250 条平行语料
    num_parallel_pairs = 5500  # 多取一点留余量

    print(f"Downloading {num_parallel_pairs} parallel pairs from flowerone/chinese-classical-corpus...")

    # 使用流式模式加载
    ds = load_dataset(
        "flowerone/chinese-classical-corpus",
        "translate",
        split="train",
        streaming=True,
    )

    pairs = []
    for i, item in enumerate(ds):
        if i >= num_parallel_pairs:
            break

        # 打印前3条样本结构
        if i < 3:
            print(f"\nSample {i} keys: {list(item.keys())}")
            print(f"  Content: {str(item)[:300]}")

        # 这个数据集的字段：task, instruction, input, output
        # task='m2c': input=白话文, output=文言文
        # task='c2m': input=文言文, output=白话文
        task = str(item.get("task", "")).strip().lower()
        input_text = str(item.get("input", "")).strip()
        output_text = str(item.get("output", "")).strip()

        classical = None
        vernacular = None

        if task == "m2c":
            # modern to classical: input是白话文, output是文言文
            vernacular = input_text
            classical = output_text
        elif task == "c2m":
            # classical to modern: input是文言文, output是白话文
            classical = input_text
            vernacular = output_text
        else:
            # 兜底：根据 instruction 判断
            inst = str(item.get("instruction", "")).strip()
            if "古文" in inst or "文言" in inst:
                # 翻译成文言文：input是白话文
                vernacular = input_text
                classical = output_text
            else:
                # 翻译成白话文：input是文言文
                classical = input_text
                vernacular = output_text

        if classical and vernacular and len(classical) > 2 and len(vernacular) > 2:
            pairs.append({
                "classical": classical,
                "vernacular": vernacular,
            })

        if (i + 1) % 1000 == 0:
            print(f"  Processed {i+1} items, collected {len(pairs)} valid pairs...")

    print(f"\nTotal valid pairs: {len(pairs)}")

    # 保存
    output_dir = PROJECT_ROOT / "data"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "parallel_corpus.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(pairs)} pairs to {output_path}")

    # 打印几个样本
    if pairs:
        print("\nSample pairs:")
        for i, p in enumerate(pairs[:3]):
            print(f"\n[{i}] Classical: {p['classical'][:60]}...")
            print(f"    Vernacular: {p['vernacular'][:60]}...")


if __name__ == "__main__":
    main()
