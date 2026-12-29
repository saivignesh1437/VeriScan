# VeriScan Windows PowerShell Launcher
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  VeriScan — AI Answer Auditor & Evidence Platform" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[SETUP] Creating Python virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
    & .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
}

if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "[SETUP] Building React frontend..." -ForegroundColor Yellow
    Push-Location frontend
    npm install --no-audit --no-fund
    npm run build
    Pop-Location
}

$env:PYTHONPATH = "$PSScriptRoot\backend"
Write-Host "[READY] Launching VeriScan at http://127.0.0.1:8000" -ForegroundColor Green
Start-Process "http://127.0.0.1:8000"
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
