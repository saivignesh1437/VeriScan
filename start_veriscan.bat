@echo off
title VeriScan - AI Answer Auditor
cd /d "%~dp0"

echo ==================================================
echo   VeriScan - Autonomous AI Answer Auditor
echo   Starting local server (Strictly Rs 0 / Offline-capable)
echo ==================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found.
    echo Creating .venv and installing dependencies...
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt
)

if not exist "frontend\dist\index.html" (
    echo [INFO] Frontend build not found. Building React app...
    pushd frontend
    call npm install --no-audit --no-fund
    call npm run build
    popd
)

set PYTHONPATH=%CD%\backend
echo.
echo [READY] VeriScan will be available at: http://127.0.0.1:8000
echo Press Ctrl+C in this window to stop the server.
echo.
start "" "http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
