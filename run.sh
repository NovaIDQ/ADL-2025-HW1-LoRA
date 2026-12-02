#!/bin/bash
# ============================================================
# run.sh - 推理脚本
# ============================================================
# 用法：
#   bash ./run.sh /path/to/model-folder /path/to/adapter_checkpoint /path/to/input.json /path/to/output.json
#
# 参数：
#   $1 - 基座模型路径（Qwen3-4B）
#   $2 - LoRA 适配器权重路径
#   $3 - 输入 JSON 文件路径
#   $4 - 输出 JSON 文件路径
# ============================================================

set -e  # 遇到错误立即退出

# 参数检查
if [ $# -ne 4 ]; then
    echo "Usage: bash $0 <model_path> <adapter_path> <input_json> <output_json>"
    echo "Example:"
    echo "  bash $0 Qwen/Qwen3-4B ./adapter_checkpoint ./data/public_test.json ./output.json"
    exit 1
fi

MODEL_PATH="$1"
ADAPTER_PATH="$2"
INPUT_JSON="$3"
OUTPUT_JSON="$4"

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

echo "============================================================"
echo "ADL Homework 2/3 - Inference Script"
echo "============================================================"
echo "Model path:       $MODEL_PATH"
echo "Adapter path:     $ADAPTER_PATH"
echo "Input file:       $INPUT_JSON"
echo "Output file:      $OUTPUT_JSON"
echo "Project root:     $PROJECT_ROOT"
echo "============================================================"

# 检查文件是否存在
if [ ! -f "$INPUT_JSON" ]; then
    echo "ERROR: Input file not found: $INPUT_JSON"
    exit 1
fi

if [ ! -d "$ADAPTER_PATH" ]; then
    echo "ERROR: Adapter checkpoint directory not found: $ADAPTER_PATH"
    exit 1
fi

# 确保输出目录存在
mkdir -p "$(dirname "$OUTPUT_JSON")"

# 运行推理
echo ""
echo "Starting inference..."
echo ""

python "$PROJECT_ROOT/code/script/inference.py" \
    --model_name_or_path "$MODEL_PATH" \
    --adapter_path "$ADAPTER_PATH" \
    --input_file "$INPUT_JSON" \
    --output_file "$OUTPUT_JSON" \
    --max_new_tokens 256

echo ""
echo "============================================================"
echo "Inference complete!"
echo "Output saved to: $OUTPUT_JSON"
echo "============================================================"
