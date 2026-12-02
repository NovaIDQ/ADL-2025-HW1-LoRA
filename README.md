# ADL Homework 2/3 — 文言文与白话文互译（Qwen3-4B + QLoRA）

基座固定为 Qwen3-4B，用 4-bit QLoRA 做指令微调，提交物只有 LoRA 适配器。公开测试集上整体困惑度从 50.83 降到 2.37，适配器 66MB，可训练参数 1651 万。

本目录同时包含 Q2 的 zero-shot / few-shot 对照实验，以及 Q3 的 Llama3-Taiwan-8B 补充实验。

## 目录结构

```
作业1/
├─ main.py                        # 交互式入口（PyCharm 里可直接运行）
├─ utils.py                       # get_prompt / get_bnb_config
├─ ppl.py                         # Perplexity 评测
├─ requirements.txt
├─ README.md
├─ report.docx / report.pdf       # 实验报告
├─ run.sh / run.bat               # TA 推理入口（4 个参数）
├─ train.sh / train.bat
├─ download.sh / download.bat     # 下载 LoRA 权重
├─ .run/                          # PyCharm 运行配置
├─ code/script/
│  ├─ train.py                    # QLoRA 训练
│  ├─ inference.py                # 推理
│  ├─ baseline.py                 # Q2：基座 zero-shot / few-shot
│  ├─ learning_curve.py           # 各 checkpoint 的 public_test PPL
│  ├─ q3_train.py                 # Q3：Llama3-Taiwan-8B 训练
│  ├─ q3_eval.py                  # Q3：PPL 评测 + 生成
│  ├─ make_figures.py             # 报告图表
│  ├─ build_docx.py               # 生成 report.docx
│  └─ download_data.py / prepare_data.py
├─ data/
│  ├─ train.json                  # 10000 条
│  ├─ public_test.json            # 250 条，带 output
│  └─ private_test.json           # 250 条，只有 instruction
├─ adapter_checkpoint/            # Q1 的 LoRA 权重
├─ q3_adapter_checkpoint/         # Q3 的 LoRA 权重
├─ figures/                       # 报告插图
└─ *.json                         # 评测与推理结果（output / ppl / baseline 等）
```

## 运行环境

| 组件 | 版本 |
|------|------|
| GPU | RTX 4060 Laptop，8GB |
| 系统 | Windows 11 |
| Python | 3.12 |
| CUDA | 12.6 |
| PyTorch | 2.13.0 + cu126 |
| transformers | 5.22.1 |
| bitsandbytes | 0.50.2 |
| peft | 0.21.2 |

`requirements.txt` 里写的是作业建议的版本（torch 2.4.1、transformers 4.51 以上、bitsandbytes 0.44.1、peft 0.13.0）。本机实际装的是上表这套，代码按实际 API 做了适配：transformers 5.x 下用原生 Trainer，模型加载改用 `dtype=`，warmup 传步数而不是比例。

安装：

```bash
pip install torch==2.4.1
pip install "transformers>=4.51.0"
pip install bitsandbytes==0.44.1 peft==0.13.0
pip install datasets accelerate tqdm
```

Linux 与 WSL2 下 bitsandbytes 开箱可用；Windows 原生环境需要 0.44 以上的版本，否则 4-bit 加载会报缺少 `libbitsandbytes`。

## 数据

语料取自 HuggingFace 上的 `flowerone/chinese-classical-corpus`（translate 配置），流式读取前 5500 组平行句对，展开成 10000 条双向指令样本，训练集、公开测试集、私有测试集按 10000 / 250 / 250 切分，随机种子 42。

每条样本两个字段：

```json
{
  "id": "abc123",
  "instruction": "翻译成白话文\n学而时习之，不亦说乎？",
  "output": "学习并且时常温习，不是很愉快吗？"
}
```

instruction 第一行是方向，第二行是原文。测试集的 instruction 只有方向和原文，output 用来算困惑度或者做对照。

重新下载与切分：

```bash
python code/script/download_data.py --num_samples 5500
python code/script/prepare_data.py --input data/parallel_corpus.json --output_dir data \
    --train_size 10000 --test_size 250 --seed 42
```

## 训练

实际使用的命令：

```bash
python code/script/train.py \
    --model_name_or_path Qwen/Qwen3-4B \
    --train_file data/train.json \
    --output_dir adapter_checkpoint \
    --num_train_epochs 2 \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --lora_rank 8 \
    --lora_alpha 16 \
    --max_seq_length 512 \
    --save_steps 200
```

在 4060 Laptop 上跑完 1250 步约 3 小时 39 分，峰值显存 6.2GB 左右。

关键参数：

| 参数 | 取值 | 说明 |
|------|------|------|
| 量化 | 4-bit NF4 + 双重量化 | 权重约 2.5GB |
| LoRA r / alpha | 8 / 16 | dropout 0.05 |
| 目标模块 | q, k, v, o, gate, up, down | 覆盖注意力与 MLP |
| 有效 batch | 2 × 8 = 16 | 梯度累积 |
| 学习率 | 2e-4，cosine | warmup 3% |
| 最大长度 | 512 | 覆盖绝大多数样本 |
| 可训练参数 | 16,515,072 | 占 0.41% |

显存不够时优先减 `--batch_size`，同时把 `--gradient_accumulation_steps` 翻倍；再不行就减 `--max_seq_length`。梯度检查点已经默认开启。

## 推理

TA 评测走 `run.sh`，四个参数依次是基座路径、适配器路径、输入文件、输出文件：

```bash
bash ./run.sh Qwen/Qwen3-4B ./adapter_checkpoint ./data/public_test.json ./output.json
```

直接调脚本：

```bash
python code/script/inference.py \
    --model_name_or_path Qwen/Qwen3-4B \
    --adapter_path adapter_checkpoint \
    --input_file data/public_test.json \
    --output_file output.json \
    --max_new_tokens 256
```

解码用贪心（`do_sample=False`）。输出只保留 `id` 与 `output` 两个字段，`output` 里不会出现 prompt、`<s>`、`</s>`、`<|im_end|>`。

```json
[
  {"id": "0094a447412998f6", "output": "高祖初年，任内秘书侍御中散。"}
]
```

私有测试集的推理结果在 `private_output.json`。

## 评测

```bash
python ppl.py --model_name_or_path Qwen/Qwen3-4B --adapter_path adapter_checkpoint \
    --test_file data/public_test.json --output ppl_result.json
```

只对译文段计算交叉熵，再按 token 数加权合并。脚本同时给出 `overall_ppl`、`average_ppl`、`median_ppl` 和逐句困惑度。

| 方案 | Overall PPL | Median | 平均输出长度 |
|------|------------|--------|-------------|
| 基座 zero-shot | 50.83 | 62.85 | 228 字 |
| 基座 few-shot（k=3） | 35.13 | 34.71 | 226 字 |
| Qwen3-4B + LoRA | 2.37 | 2.04 | 28 字 |

## Q2：zero-shot 与 few-shot

两个实验都在未微调的基座上跑，prompt 换掉微调那一步即可：

```bash
python code/script/baseline.py --mode zero_shot --gen_samples 40
python code/script/baseline.py --mode few_shot --num_shots 3 --gen_samples 40
```

few-shot 的示例按方向分组后从训练集抽取，只取译文不超过 40 字的样本，固定种子 42。结果写入 `baseline_results.json` 与两个 `baseline_*_output.json`。

## Q3：Llama3-Taiwan-8B 补充实验

8B 模型在 8GB 显存上装不下 batch 2，序列截到 384，batch 降到 1、梯度累积 16：

```bash
python code/script/q3_train.py --model_name_or_path D:/hf/llama3_taiwan_8b \
    --output_dir q3_adapter_checkpoint --num_train_epochs 1 \
    --batch_size 1 --gradient_accumulation_steps 16 --max_seq_length 384 --save_steps 150

python code/script/q3_eval.py --model_name_or_path D:/hf/llama3_taiwan_8b \
    --adapter_path q3_adapter_checkpoint --output q3_result.json
```

注意 `q3_train.py` 没有调用 `prepare_model_for_kbit_training`：它会把 `lm_head` 等 bf16 权重上采成 fp32，8GB 显存直接溢出到共享内存，单步耗时变成三倍。脚本里改成手动冻结基座、开梯度检查点，峰值 6.4GB。

这一轮 625 步跑完用了 2.5 小时，训练损失 1.16。公开测试集整体困惑度 2.94，中位数 2.59，90 分位 6.03，比 Qwen3-4B 的 2.37 高约 24%。差距主要来自训练量：步数是 Qwen 方案的一半，序列截到 384 之后长句被砍的比例更高，8B 权重的 4-bit 量化误差也比 4B 大。两个模型的评测口径一致，同一个 `public_test`、同一个 `ppl.py`、同一套 prompt 结构，所以 2.94 不能直接说明 8B 更弱；补到 1250 步、用满 512 长度，结论可能反过来。逐项对比和生成样例见报告第 6 章。

| 指标 | Qwen3-4B + LoRA | Llama3-Taiwan-8B + LoRA |
|------|----------------|------------------------|
| Overall PPL | 2.37 | 2.94 |
| Median PPL | 2.04 | 2.59 |
| 最大序列长度 | 512 | 384 |
| 训练步数 / 耗时 | 1250 / 3.7 小时 | 625 / 2.5 小时 |

## 生成报告

```bash
python code/script/make_figures.py      # 输出到 figures/
python code/script/build_docx.py        # 读取结果文件，生成 report.docx
```

图表和表格里的数字都从 `ppl_result.json`、`baseline_results.json`、`q3_result.json` 等文件读取，不写死。`report.pdf` 由 `report.docx` 导出。

## 权重下载

`adapter_checkpoint/` 需要单独上传。打包：

```bash
cd adapter_checkpoint
zip -r adapter_weights.zip adapter_config.json adapter_model.safetensors
```

把 zip 传到 Google Drive，再把 `download.sh` 和 `download.bat` 里的 `GOOGLE_DRIVE_FILE_ID` 换成实际的文件 ID。TA 推理前执行 `bash download.sh` 即可。

## Prompt 格式

Qwen3 用原生 ChatML：

```
<|im_start|>system
You are a helpful assistant that translates between Classical Chinese (文言文) and Vernacular Chinese (白话文). Always output only the translation result without any extra explanation.<|im_end|>
<|im_start|>user
翻译成文言文
春天来了，花儿都开了。<|im_end|>
<|im_start|>assistant
```

`get_prompt()` 与训练、评测、推理三处共用，改动时只需改这一个函数。

## 常见问题

**Windows 上 bitsandbytes 报错。** 升到 0.44 以上，或者换 WSL2。0.43 及更早的版本没有 Windows 预编译轮子，4-bit 加载会失败。

**显存不足。** 先减 batch，再增梯度累积，最后减序列长度。4060 的 8GB 下 batch 2 + 512 长度是实测能稳住的上限。

**模型下载慢。** 设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

**训练结束但目录里没有 `adapter_model.safetensors`。** 看日志最后有没有 `Saving LoRA adapter` 这一行。训练被 Ctrl+C 中断时不会保存，用 `--save_steps` 控制中途落盘的频率。
