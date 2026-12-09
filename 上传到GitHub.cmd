@echo off
rem ASCII-only on purpose: a .cmd with Chinese text can be misparsed by cmd's
rem codepage handling. All Chinese UI lives in git_push.ps1 (UTF-8 with BOM).
chcp 65001 >nul
title CBA - Upload to GitHub
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0git_push.ps1" %*
set "rc=%errorlevel%"

if not "%rc%"=="0" (
    echo.
    echo [exit code %rc%] upload not finished. If the window closed too fast,
    echo run git_push.ps1 from PowerShell to read the message.
    pause >nul
)
