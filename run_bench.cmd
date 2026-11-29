@echo off
REM ============================================================
REM  Tran-Transformer V6.1 真实语料 A/B 基准
REM  240 条记忆 / 200 训练 / 165 验证 / soft+hard 双标签 / 数据量扫描
REM  预计 3-4 分钟（RTX 5060 Ti）
REM ============================================================
setlocal
cd /d "%~dp0"

set PY=C:\Users\OS\.workbuddy\binaries\python\envs\factory\Scripts\python.exe
if not exist "%PY%" (
  echo [ERROR] 找不到 CUDA 版 Python: %PY%
  pause
  exit /b 1
)

"%PY%" bench_ab_real.py --steps 1500 --seeds 2 --label both --sweep
echo.
echo 结果已写入 bench_ab_real.json
pause
