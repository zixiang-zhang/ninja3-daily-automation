@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ==================================================
echo   忍者必须死3 全自动日常助手 (24小时定时托管模式)
echo   每15分钟巡检通灵兽巡逻/小屋修炼，每日05:05重置
echo ==================================================
python.exe run_cli.py --daemon
pause
