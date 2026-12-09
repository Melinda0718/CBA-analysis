@echo off
chcp 65001 >nul
title CBA · 上传到 GitHub
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0git_push.ps1" %*
set "rc=%errorlevel%"

if not "%rc%"=="0" (
    echo.
    echo [退出码 %rc%] 上传没有完成。
    pause >nul
)
