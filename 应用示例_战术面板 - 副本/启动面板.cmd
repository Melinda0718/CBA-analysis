@echo off
chcp 65001 >nul
title CBA 战术面板 · 一键启动
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_panel.ps1" %*
set "rc=%errorlevel%"

if not "%rc%"=="0" (
    echo.
    echo [面板] 启动失败（退出码 %rc%）。按任意键关闭。
    pause >nul
)
