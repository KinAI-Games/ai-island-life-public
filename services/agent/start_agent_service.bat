@echo off
setlocal
title AI Island Agent Service (8092 - Keep Running)
cd /d "%~dp0"
chcp 65001 >nul

echo [agent] island-agent service
echo [agent] workspace: %CD%
echo [agent] repo-root .env is loaded by Python settings (real env wins).

where uv >nul 2>&1
if errorlevel 1 (
    echo [agent] uv not found on PATH. Install uv first: https://docs.astral.sh/uv/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [agent] first run: uv sync --frozen --no-dev
    uv sync --frozen --no-dev
    if errorlevel 1 (
        echo [agent] uv sync failed.
        pause
        exit /b 1
    )
)

echo [agent] starting server; logs in ..\..\logs\agent-server.log
uv run --frozen python -m island_agent.main

echo.
echo [agent] service exited.
pause
