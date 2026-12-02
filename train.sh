#!/bin/bash
# ============================================================
# train.sh - 训练脚本（便捷启动）
# ============================================================
# 用法：
#   bash train.sh
#
# 环境变量（可选）：
#   MODEL_NAME    - 基座模型名称/路径（默认 Qwen/Qwen3-4B）
#   TRAIN_FILE    - 训练数据路径（默认 data/train.json）
#   OUTPUT_DIR    - 输出目录（默认 adapter_checkpoint）
#   EPOCHS        - 训练轮数（默认 3）
#   BATCH_SIZE    - batch size（默认 4）
#   LR            - 学习率（默认 2e-4）
#   LORA_RANK     - LoRA rank（默认 8）
#   LORA_ALPHA    - LoRA alpha（默认 16）
#   MAX_SEQ_LEN   - 最大序列长度（默认 512）
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
TRAIN_FILE="${TRAIN_FILE:-$SCRIPT_DIR/data/train.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/adapter_checkpoint}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-2e-4}"
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-512}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
SEED="${SEED:-42}"

echo "============================================================"
echo "ADL Homework 2/3 - LoRA Training"
echo "============================================================"
echo "Model:        $MODEL_NAME"
echo "Train file:   $TRAIN_FILE"
echo "Output dir:   $OUTPUT_DIR"
echo "Epochs:       $EPOCHS"
echo "Batch size:   $BATCH_SIZE"
echo "Grad accum:   $GRAD_ACCUM"
echo "Learning rate: $LR"
echo "LoRA rank:    $LORA_RANK"
echo "LoRA alpha:   $LORA_ALPHA"
echo "Max seq len:  $MAX_SEQ_LEN"
echo "Seed:         $SEED"
echo "============================================================"
echo ""

python "$SCRIPT_DIR/code/script/train.py" \
    --model_name_or_path "$MODEL_NAME" \
    --train_file "$TRAIN_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --learning_rate "$LR" \
    --lora_rank "$LORA_RANK" \
    --lora_alpha "$LORA_ALPHA" \
    --lora_dropout "$LORA_DROPOUT" \
    --max_seq_length "$MAX_SEQ_LEN" \
    --warmup_ratio "$WARMUP_RATIO" \
    --seed "$SEED" \
    --logging_steps 10 \
    --save_steps 200

echo ""
echo "============================================================"
echo "Training complete!"
echo "LoRA adapter saved to: $OUTPUT_DIR"
echo "============================================================"
