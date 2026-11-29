@echo off
REM ============================================================
REM  Tran-Transformer V6.1 面板一键启动
REM  用 WorkBuddy 自带的 CUDA 版 Python（torch 2.11+cu128, RTX 可用）
REM  项目 .venv 里没有 torch，直接用它会报 ModuleNotFoundError
REM ============================================================
setlocal
cd /d "%~dp0"

set PY=C:\Users\OS\.workbuddy\binaries\python\envs\factory\Scripts\python.exe
if not exist "%PY%" (
  echo [ERROR] 找不到 CUDA 版 Python: %PY%
  echo 请改用: .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
  pause
  exit /b 1
)

set PORT=5000
if not "%~1"=="" set PORT=%~1

echo 启动类脑监控面板 http://127.0.0.1:%PORT%
"%PY%" app.py --port %PORT%
pause
