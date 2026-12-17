@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
where pythonw.exe >nul 2>&1
if not errorlevel 1 (
    start "" pythonw.exe run_gui.py
    exit
)
where pyw.exe >nul 2>&1
if not errorlevel 1 (
    start "" pyw.exe -3 run_gui.py
    exit
)
where python.exe >nul 2>&1
if not errorlevel 1 (
    python.exe run_gui.py
    if errorlevel 1 pause
    exit /b
)
where py.exe >nul 2>&1
if not errorlevel 1 (
    py.exe -3 run_gui.py
    if errorlevel 1 pause
    exit /b
)
echo [错误] 未检测到 Python，请先安装 Python 3.9+ 并运行【一键安装依赖.bat】！
pause
exit /b 1
