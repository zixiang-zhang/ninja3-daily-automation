@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   忍卷助手 · 一键 Nuitka 零源码编译与发布打包
echo ============================================================
set /p VER=请输入本次发布版本号（直接回车默认 1.0.1）: 
if "%VER%"=="" set VER=1.0.1
echo.
echo 正在编译 v%VER% ...（二次及以后构建会自动命中缓存，速度大幅加快）
python -u build_release.py --version %VER%
if errorlevel 1 (
    echo.
    echo [失败] 编译出现错误，请查看上方日志。
    pause
    exit /b 1
)
echo.
echo ============================================================
echo   编译成功！产物目录: D:\Antigravity_code\release_out
echo   可打开网页后台发布强制更新:
echo   https://nmd3-license-server.zixiang-zhang2003.workers.dev/admin/panel
echo ============================================================
explorer "D:\Antigravity_code\release_out"
pause
