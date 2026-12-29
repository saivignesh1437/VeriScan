@echo off
title VeriScan Automated Test Suite
cd /d "%~dp0"
set PYTHONPATH=%CD%\backend
".venv\Scripts\python.exe" -m pytest -v
pause
