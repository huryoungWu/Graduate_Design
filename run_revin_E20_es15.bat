@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

set "PY=D:\Python\python.exe"
set "OUT=forecasting\results_revin_E20_es15"

if not exist "%PY%" (
    echo [ERROR] Python not found: %PY%
    pause
    exit /b 1
)

echo ============================================================
echo [1/2] itransformer_revin (epochs=20, early stop patience=15)
echo ============================================================
"%PY%" -X utf8 run_itransformer_revin_opt_offline.py --datasets "[mianyang,psm,swat,wadi,wuhan]" --models "[itransformer_revin]" --mode direct --epochs 20 --early-stop-patience 15 --early-stop-min-delta 1e-4 --early-stop-val-windows 5000 --out-root "%OUT%"
if errorlevel 1 (
    echo [ERROR] itransformer_revin failed.
    pause
    exit /b 1
)

echo ============================================================
echo [2/2] revin_dual_hybrid_loss (epochs=20, early stop patience=15)
echo ============================================================
"%PY%" -X utf8 run_revin_dual_v2_offline.py --datasets "[mianyang,psm,swat,wadi,wuhan]" --models "[revin_dual_hybrid_loss]" --mode direct --epochs 20 --early-stop-patience 15 --early-stop-min-delta 1e-4 --early-stop-val-windows 5000 --out-root "%OUT%"
if errorlevel 1 (
    echo [ERROR] revin_dual_hybrid_loss failed.
    pause
    exit /b 1
)

echo.
echo [DONE] Results saved under: %OUT%
echo        - %OUT%\direct\itransformer_revin\
echo        - %OUT%\direct\revin_dual_hybrid_loss\
pause
endlocal
