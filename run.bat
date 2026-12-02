@echo off
REM ============================================================
REM run.bat - Windows 推理脚本
REM ============================================================
REM 用法：
REM   run.bat <model_path> <adapter_path> <input_json> <output_json>
REM
REM 示例：
REM   run.bat Qwen/Qwen3-4B adapter_checkpoint data/public_test.json output.json
REM ============================================================

if "%~4"=="" (
    echo Usage: run.bat ^<model_path^> ^<adapter_path^> ^<input_json^> ^<output_json^>
    echo Example:
    echo   run.bat Qwen/Qwen3-4B adapter_checkpoint data/public_test.json output.json
    exit /b 1
)

set MODEL_PATH=%~1
set ADAPTER_PATH=%~2
set INPUT_JSON=%~3
set OUTPUT_JSON=%~4

echo ============================================================
echo ADL Homework 2/3 - Inference Script (Windows)
echo ============================================================
echo Model path:       %MODEL_PATH%
echo Adapter path:     %ADAPTER_PATH%
echo Input file:       %INPUT_JSON%
echo Output file:      %OUTPUT_JSON%
echo ============================================================

if not exist "%INPUT_JSON%" (
    echo ERROR: Input file not found: %INPUT_JSON%
    exit /b 1
)

if not exist "%ADAPTER_PATH%" (
    echo ERROR: Adapter checkpoint directory not found: %ADAPTER_PATH%
    exit /b 1
)

REM 确保输出目录存在
for %%F in ("%OUTPUT_JSON%") do mkdir "%%~dpF" 2>nul

echo.
echo Starting inference...
echo.

python "%~dp0code\script\inference.py" ^
    --model_name_or_path "%MODEL_PATH%" ^
    --adapter_path "%ADAPTER_PATH%" ^
    --input_file "%INPUT_JSON%" ^
    --output_file "%OUTPUT_JSON%" ^
    --max_new_tokens 256

echo.
echo ============================================================
echo Inference complete!
echo Output saved to: %OUTPUT_JSON%
echo ============================================================
