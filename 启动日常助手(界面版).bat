@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
where pythonw.exe >nul 2>&1
if errorlevel 1 (
    python.exe run_gui.py
    if errorlevel 1 pause
    exit /b
)
start "" pythonw.exe run_gui.py
exit
