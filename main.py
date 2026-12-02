"""
main.py - ADL Homework 2/3 统一入口（PyCharm 友好）

在 PyCharm 中直接运行此脚本，通过菜单选择要执行的步骤：
  1. 下载数据
  2. 准备数据
  3. 训练模型
  4. 推理预测
  5. 评测 PPL
  0. 退出

也可以通过命令行参数直接执行某个步骤：
  python main.py download
  python main.py prepare
  python main.py train
  python main.py inference
  python main.py eval
"""

import os
import sys
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_download_data():
    """步骤1: 下载平行语料数据"""
    from code.script.download_data import main as download_main
    print("\n" + "=" * 60)
    print("步骤 1/5: 下载文言文-白话文平行语料")
    print("=" * 60)
    # 使用默认参数运行
    sys.argv = [
        "download_data.py",
        "--source", "huggingface",
        "--output_dir", str(PROJECT_ROOT / "data"),
    ]
    download_main()


def run_prepare_data():
    """步骤2: 准备训练/测试数据"""
    from code.script.prepare_data import main as prepare_main
    print("\n" + "=" * 60)
    print("步骤 2/5: 准备数据集（构建指令 + 切分）")
    print("=" * 60)
    sys.argv = [
        "prepare_data.py",
        "--input", str(PROJECT_ROOT / "data" / "parallel_corpus.json"),
        "--output_dir", str(PROJECT_ROOT / "data"),
        "--train_size", "10000",
        "--test_size", "250",
        "--seed", "42",
    ]
    prepare_main()


def run_train():
    """步骤3: LoRA 训练"""
    from code.script.train import main as train_main
    print("\n" + "=" * 60)
    print("步骤 3/5: LoRA 指令微调训练")
    print("=" * 60)
    sys.argv = [
        "train.py",
        "--model_name_or_path", "Qwen/Qwen3-4B",
        "--train_file", str(PROJECT_ROOT / "data" / "train.json"),
        "--output_dir", str(PROJECT_ROOT / "adapter_checkpoint"),
        "--num_train_epochs", "3",
        "--batch_size", "4",
        "--gradient_accumulation_steps", "4",
        "--learning_rate", "2e-4",
        "--lora_rank", "8",
        "--lora_alpha", "16",
        "--lora_dropout", "0.05",
        "--max_seq_length", "512",
        "--logging_steps", "10",
        "--save_steps", "200",
        "--seed", "42",
    ]
    train_main()


def run_inference():
    """步骤4: 推理预测"""
    from code.script.inference import main as inference_main
    print("\n" + "=" * 60)
    print("步骤 4/5: 推理预测")
    print("=" * 60)
    sys.argv = [
        "inference.py",
        "--model_name_or_path", "Qwen/Qwen3-4B",
        "--adapter_path", str(PROJECT_ROOT / "adapter_checkpoint"),
        "--input_file", str(PROJECT_ROOT / "data" / "public_test.json"),
        "--output_file", str(PROJECT_ROOT / "output.json"),
        "--max_new_tokens", "256",
    ]
    inference_main()


def run_eval_ppl():
    """步骤5: PPL 评测"""
    from ppl import main as ppl_main
    print("\n" + "=" * 60)
    print("步骤 5/5: Perplexity 评测")
    print("=" * 60)
    sys.argv = [
        "ppl.py",
        "--model_name_or_path", "Qwen/Qwen3-4B",
        "--adapter_path", str(PROJECT_ROOT / "adapter_checkpoint"),
        "--test_file", str(PROJECT_ROOT / "data" / "public_test.json"),
        "--output", str(PROJECT_ROOT / "ppl_result.json"),
    ]
    ppl_main()


def run_all():
    """依次执行所有步骤"""
    print("\n" + "#" * 60)
    print("#  一键执行所有步骤")
    print("#" * 60)
    run_download_data()
    run_prepare_data()
    run_train()
    run_inference()
    run_eval_ppl()
    print("\n" + "#" * 60)
    print("#  所有步骤执行完毕！")
    print("#" * 60)


MENU = """
============================================================
  ADL Homework 2/3 - 文言文↔白话文互译 (LoRA + Qwen3-4B)
============================================================
  1. 下载数据 (Download parallel corpus)
  2. 准备数据 (Prepare train/test splits)
  3. 训练模型 (LoRA fine-tuning)
  4. 推理预测 (Inference)
  5. 评测 PPL (Perplexity evaluation)
  6. 一键执行 (Run all steps)
  0. 退出 (Exit)
============================================================
"""


def interactive_menu():
    """交互式菜单"""
    while True:
        print(MENU)
        choice = input("请选择操作 [0-6]: ").strip()

        if choice == "1":
            run_download_data()
        elif choice == "2":
            run_prepare_data()
        elif choice == "3":
            run_train()
        elif choice == "4":
            run_inference()
        elif choice == "5":
            run_eval_ppl()
        elif choice == "6":
            run_all()
        elif choice == "0":
            print("退出程序。再见！")
            break
        else:
            print(f"无效选项: {choice}，请输入 0-6 之间的数字。")


def main():
    # 如果有命令行参数，直接执行对应步骤
    if len(sys.argv) > 1:
        step = sys.argv[1].lower()
        steps = {
            "download": run_download_data,
            "prepare": run_prepare_data,
            "train": run_train,
            "inference": run_inference,
            "eval": run_eval_ppl,
            "all": run_all,
        }
        if step in steps:
            steps[step]()
            return
        else:
            print(f"未知步骤: {step}")
            print("可用步骤: download, prepare, train, inference, eval, all")
            sys.exit(1)

    # 否则显示交互式菜单
    interactive_menu()


if __name__ == "__main__":
    main()
