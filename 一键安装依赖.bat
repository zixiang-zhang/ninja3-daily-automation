@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================
echo   忍者必须死3 自动日常助手 - 一键安装依赖
echo ==================================================
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.9+ 并勾选 Add Python to PATH！
    pause
    exit /b 1
)
echo 正在通过国内镜像安装轻量依赖 (仅 ~50MB，无需下载大模型)...
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
echo.
echo 安装完成！现在可以双击【启动日常助手(界面版).bat】使用了！
pause
