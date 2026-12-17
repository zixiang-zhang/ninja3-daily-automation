@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================
echo   忍者必须死3 自动日常助手 - 一键安装依赖
echo ==================================================
set "PY_CMD="
where python.exe >nul 2>&1 && set "PY_CMD=python.exe"
if not defined PY_CMD (
    where py.exe >nul 2>&1 && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    echo [错误] 未检测到 Python，请先安装 Python 3.9+ 并勾选 Add Python to PATH！
    pause
    exit /b 1
)
echo 正在通过国内镜像安装轻量依赖 (约 75MB，含离线高精度 RapidOCR 引擎，无需下载大模型)...
%PY_CMD% -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo.
    echo [错误] 依赖安装失败，请检查网络后重试，或手动运行: %PY_CMD% -m pip install -r requirements.txt
    pause
    exit /b 1
)
echo.
echo 安装完成！现在可以双击【启动日常助手(界面版).bat】使用了！
pause
