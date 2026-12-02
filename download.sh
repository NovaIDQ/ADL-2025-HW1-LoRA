#!/bin/bash
# ============================================================
# download.sh - 下载 LoRA 适配器权重
# ============================================================
# 功能：
#   下载 LoRA 适配器权重到 adapter_checkpoint/ 目录
#   不下载基座模型权重，不安装 pip 包
#
# 输出：
#   adapter_checkpoint/adapter_config.json
#   adapter_checkpoint/adapter_model.safetensors
#
# 约束：
#   - 总下载大小 < 4GB
#   - 执行时长 < 1 小时
#   - 下载链接有效期 >= 3 周
# ============================================================

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="$SCRIPT_DIR/adapter_checkpoint"

echo "============================================================"
echo "ADL Homework 2/3 - Download LoRA Adapter"
echo "============================================================"
echo "Output directory: $OUTPUT_DIR"
echo "============================================================"

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# ============================================================
# 配置下载链接
# ============================================================
# 将训练好的 LoRA 权重上传到 Google Drive，然后将 FILE_ID 替换为实际的文件ID
# 或者使用 Hugging Face / 其他可直链下载的云存储
#
# 示例：Google Drive 文件
#   https://drive.google.com/file/d/<FILE_ID>/view
# ============================================================

# TODO: 替换为实际的 Google Drive 文件 ID
GOOGLE_DRIVE_FILE_ID="REPLACE_WITH_YOUR_FILE_ID"

# 或者使用直接下载链接（HuggingFace / 其他）
DIRECT_DOWNLOAD_URL=""

# ============================================================
# 下载逻辑
# ============================================================

if [ -n "$DIRECT_DOWNLOAD_URL" ]; then
    # 方式一：直接下载
    echo "Downloading from direct URL..."
    cd "$OUTPUT_DIR"
    wget -q --show-progress "$DIRECT_DOWNLOAD_URL" -O adapter_weights.zip

elif [ -n "$GOOGLE_DRIVE_FILE_ID" ] && [ "$GOOGLE_DRIVE_FILE_ID" != "REPLACE_WITH_YOUR_FILE_ID" ]; then
    # 方式二：Google Drive (使用 gdown)
    echo "Downloading from Google Drive (file ID: $GOOGLE_DRIVE_FILE_ID)..."
    cd "$OUTPUT_DIR"

    # 尝试使用 gdown
    if command -v gdown &> /dev/null; then
        gdown "$GOOGLE_DRIVE_FILE_ID" -O adapter_weights.zip
    else
        echo "WARNING: gdown not found, trying wget..."
        # wget 方式下载 Google Drive 文件（大文件需要确认）
        wget --quiet --show-progress \
            "https://drive.google.com/uc?export=download&id=$GOOGLE_DRIVE_FILE_ID" \
            -O adapter_weights.zip
    fi
else
    echo ""
    echo "ERROR: No download source configured!"
    echo "Please set GOOGLE_DRIVE_FILE_ID or DIRECT_DOWNLOAD_URL in download.sh"
    echo ""
    echo "For Google Drive:"
    echo "  1. Upload adapter_checkpoint zip to Google Drive"
    echo "  2. Get the file ID from the share URL"
    echo "  3. Set GOOGLE_DRIVE_FILE_ID in this script"
    echo ""
    echo "For direct URL:"
    echo "  1. Upload to a service that provides direct download links"
    echo "  2. Set DIRECT_DOWNLOAD_URL in this script"
    exit 1
fi

# ============================================================
# 解压
# ============================================================
echo ""
echo "Extracting files..."
cd "$OUTPUT_DIR"

if [ -f adapter_weights.zip ]; then
    unzip -q adapter_weights.zip
    rm adapter_weights.zip
    echo "Extraction complete."
else
    echo "WARNING: No zip file found, checking if files already exist..."
fi

# ============================================================
# 验证必要文件
# ============================================================
echo ""
echo "Verifying downloaded files..."

REQUIRED_FILES=("adapter_config.json" "adapter_model.safetensors")
MISSING_FILES=()

for f in "${REQUIRED_FILES[@]}"; do
    if [ -f "$OUTPUT_DIR/$f" ]; then
        echo "  ✓ $f"
    else
        echo "  ✗ $f (MISSING)"
        MISSING_FILES+=("$f")
    fi
done

echo ""
if [ ${#MISSING_FILES[@]} -gt 0 ]; then
    echo "ERROR: Missing required files: ${MISSING_FILES[*]}"
    echo "Contents of $OUTPUT_DIR:"
    ls -la "$OUTPUT_DIR"
    exit 1
else
    echo "============================================================"
    echo "Download complete! All required files are present."
    echo "============================================================"
    ls -lh "$OUTPUT_DIR"
fi
