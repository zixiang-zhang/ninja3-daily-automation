@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ==================================================
echo   忍者必须死3 全自动日常助手 (一键执行模式)
echo ==================================================
set "PY_CMD="
where python.exe >nul 2>&1 && set "PY_CMD=python.exe"
if not defined PY_CMD (
    where py.exe >nul 2>&1 && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    echo [错误] 未检测到 Python，请先安装 Python 3.9+！
    pause
    exit /b 1
)
%PY_CMD% run_cli.py
echo.
echo 执行完成，按任意键关闭窗口...
pause >nul
