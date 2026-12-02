@echo off
REM ============================================================
REM train.bat - Windows 训练脚本
REM ============================================================
REM 用法：直接双击或在命令行运行 train.bat
REM
REM 可通过环境变量自定义参数：
REM   set MODEL_NAME=Qwen/Qwen3-4B
REM   set EPOCHS=3
REM   set BATCH_SIZE=4
REM   set LR=2e-4
REM   set LORA_RANK=8
REM   set LORA_ALPHA=16
REM ============================================================

if "%MODEL_NAME%"=="" set MODEL_NAME=Qwen/Qwen3-4B
if "%TRAIN_FILE%"=="" set TRAIN_FILE=data/train.json
if "%OUTPUT_DIR%"=="" set OUTPUT_DIR=adapter_checkpoint
if "%EPOCHS%"=="" set EPOCHS=3
if "%BATCH_SIZE%"=="" set BATCH_SIZE=4
if "%GRAD_ACCUM%"=="" set GRAD_ACCUM=4
if "%LR%"=="" set LR=2e-4
if "%LORA_RANK%"=="" set LORA_RANK=8
if "%LORA_ALPHA%"=="" set LORA_ALPHA=16
if "%LORA_DROPOUT%"=="" set LORA_DROPOUT=0.05
if "%MAX_SEQ_LEN%"=="" set MAX_SEQ_LEN=512
if "%WARMUP_RATIO%"=="" set WARMUP_RATIO=0.03
if "%SEED%"=="" set SEED=42

echo ============================================================
echo ADL Homework 2/3 - LoRA Training (Windows)
echo ============================================================
echo Model:         %MODEL_NAME%
echo Train file:    %TRAIN_FILE%
echo Output dir:    %OUTPUT_DIR%
echo Epochs:        %EPOCHS%
echo Batch size:    %BATCH_SIZE%
echo Grad accum:    %GRAD_ACCUM%
echo Learning rate: %LR%
echo LoRA rank:     %LORA_RANK%
echo LoRA alpha:    %LORA_ALPHA%
echo Max seq len:   %MAX_SEQ_LEN%
echo Seed:          %SEED%
echo ============================================================
echo.

python "%~dp0code\script\train.py" ^
    --model_name_or_path "%MODEL_NAME%" ^
    --train_file "%TRAIN_FILE%" ^
    --output_dir "%OUTPUT_DIR%" ^
    --num_train_epochs %EPOCHS% ^
    --batch_size %BATCH_SIZE% ^
    --gradient_accumulation_steps %GRAD_ACCUM% ^
    --learning_rate %LR% ^
    --lora_rank %LORA_RANK% ^
    --lora_alpha %LORA_ALPHA% ^
    --lora_dropout %LORA_DROPOUT% ^
    --max_seq_length %MAX_SEQ_LEN% ^
    --warmup_ratio %WARMUP_RATIO% ^
    --seed %SEED% ^
    --logging_steps 10 ^
    --save_steps 200

echo.
echo ============================================================
echo Training complete!
echo LoRA adapter saved to: %OUTPUT_DIR%
echo ============================================================
