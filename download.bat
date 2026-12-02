@echo off
REM ============================================================
REM download.bat - Windows 下载 LoRA 权重
REM ============================================================
REM 功能：下载 LoRA 适配器权重到 adapter_checkpoint 目录
REM 不下载基座模型权重，不安装 pip 包
REM ============================================================

set OUTPUT_DIR=%~dp0adapter_checkpoint

echo ============================================================
echo ADL Homework 2/3 - Download LoRA Adapter (Windows)
echo ============================================================
echo Output directory: %OUTPUT_DIR%
echo ============================================================

if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

REM ============================================================
REM 配置下载链接 - 训练完成后修改此处
REM ============================================================
set GOOGLE_DRIVE_FILE_ID=REPLACE_WITH_YOUR_FILE_ID
set DIRECT_DOWNLOAD_URL=

if not "%DIRECT_DOWNLOAD_URL%"=="" goto download_direct
if not "%GOOGLE_DRIVE_FILE_ID%"=="REPLACE_WITH_YOUR_FILE_ID" goto download_gdrive

echo.
echo ERROR: No download source configured!
echo Please set GOOGLE_DRIVE_FILE_ID or DIRECT_DOWNLOAD_URL in download.bat
exit /b 1

:download_direct
echo Downloading from direct URL...
cd /d "%OUTPUT_DIR%"
powershell -Command "Invoke-WebRequest -Uri '%DIRECT_DOWNLOAD_URL%' -OutFile 'adapter_weights.zip'"
goto extract

:download_gdrive
echo Downloading from Google Drive (file ID: %GOOGLE_DRIVE_FILE_ID%)...
cd /d "%OUTPUT_DIR%"
python -m gdown "%GOOGLE_DRIVE_FILE_ID%" -O adapter_weights.zip
if errorlevel 1 (
    echo gdown failed, trying direct download...
    powershell -Command "Invoke-WebRequest -Uri 'https://drive.google.com/uc?export=download^&id=%GOOGLE_DRIVE_FILE_ID%' -OutFile 'adapter_weights.zip'"
)
goto extract

:extract
echo.
echo Extracting files...
cd /d "%OUTPUT_DIR%"
if exist adapter_weights.zip (
    powershell -Command "Expand-Archive -Path 'adapter_weights.zip' -DestinationPath '.' -Force"
    del adapter_weights.zip
    echo Extraction complete.
) else (
    echo WARNING: No zip file found.
)

echo.
echo Verifying downloaded files...
if exist adapter_config.json (
    echo   [OK] adapter_config.json
) else (
    echo   [MISSING] adapter_config.json
)
if exist adapter_model.safetensors (
    echo   [OK] adapter_model.safetensors
) else (
    echo   [MISSING] adapter_model.safetensors
)

echo.
echo ============================================================
echo Download complete!
echo ============================================================
dir "%OUTPUT_DIR%"
