@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

rem ============================================================
rem  Forecasting: all datasets, 13 models, H=20, mode=both
rem  Uses cleaned dataset cache (forecasting\cache_clean) by default.
rem  Step 1: run_horizon_sweep.py (direct + rolling + robustness)
rem  Step 2: entropy_ranking.py (generalization / robustness /
rem          cross-domain stability + entropy-weight ranking)
rem  Resumable: existing metrics.json are skipped; use --force to rerun.
rem ============================================================

set "PY=D:\Python\python.exe"

set "H=60"
set "MODE=both"
set "USE_CLEAN=True"
set "DATASETS=all"
set "OUT_ROOT=forecasting\results_clean_all_H60_[lstm,seq2seq_lstm,rnn, micn, timesnet, tcn, moderntcn]"

set "MODELS= [lstm,seq2seq_lstm,rnn, micn, timesnet, tcn, moderntcn]"

if not exist "%PY%" (
    echo [ERROR] Python not found: %PY%
    if /i "%~1" neq "--nopause" pause
    exit /b 1
)
if not exist "forecasting\run_horizon_sweep.py" (
    echo [ERROR] Please run this script from the project root directory.
    if /i "%~1" neq "--nopause" pause
    exit /b 1
)
if not exist "forecasting\cache_clean\swat\meta.json" (
    echo [ERROR] Cleaned cache not found: forecasting\cache_clean
    echo         Run: python -I forecasting\data.py --datasets all --force
    if /i "%~1" neq "--nopause" pause
    exit /b 1
)

echo ============================================================
echo [1/2] run_horizon_sweep.py
echo   datasets = %DATASETS%
echo   models   = %MODELS%
echo   horizons = [%H%]
echo   mode     = %MODE%
echo   use_clean= %USE_CLEAN%
echo   out_root = %OUT_ROOT%
echo ============================================================

"%PY%" -I -X utf8 forecasting\run_horizon_sweep.py --horizons "[%H%]" --datasets "%DATASETS%" --models "%MODELS%" --mode %MODE% --use-clean %USE_CLEAN% --out-root "%OUT_ROOT%"
if errorlevel 1 (
    echo [ERROR] run_horizon_sweep.py failed.
    if /i "%~1" neq "--nopause" pause
    exit /b 1
)

echo ============================================================
echo [2/2] entropy_ranking.py
echo ============================================================

"%PY%" -I -X utf8 forecasting\entropy_ranking.py --root "%OUT_ROOT%" --horizon %H% --mode %MODE%
if errorlevel 1 (
    echo [ERROR] entropy_ranking.py failed.
    if /i "%~1" neq "--nopause" pause
    exit /b 1
)

echo.
echo [DONE] Results saved under: %OUT_ROOT%
echo        - %OUT_ROOT%\direct\...
echo        - %OUT_ROOT%\rolling\...
echo        - %OUT_ROOT%\entropy_ranking\entropy_ranking.csv
if /i "%~1" neq "--nopause" pause
endlocal
