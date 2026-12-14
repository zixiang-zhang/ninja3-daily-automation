@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ==================================================
echo   忍者必须死3 全自动日常助手 (一键执行模式)
echo ==================================================
python.exe run_cli.py
echo.
echo 执行完成，按任意键关闭窗口...
pause >nul
