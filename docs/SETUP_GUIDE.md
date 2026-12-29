# VeriScan Setup Guide

## Prerequisites

- **OS**: Windows 11 (works on Windows 10/macOS/Linux as well)
- **Python**: 3.12 (installed locally)
- **Node.js**: 20+ (only needed if rebuilding the frontend)
- **RAM**: 8–16 GB (CPU-only; no GPU required)
- **Budget**: ₹0 (no paid APIs or billing required)

## Option A: One-Click Launch (Recommended)

Double-click **`start_veriscan.bat`** in the project folder.

This script:
1. Creates `.venv` and installs backend dependencies if missing.
2. Builds the React frontend if `frontend/dist` is missing.
3. Starts FastAPI at `http://127.0.0.1:8000` and opens your browser.

## Option B: Manual Setup

```powershell
# 1. Create virtual environment & install core backend packages
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 2. (Optional) Install CPU Sentence Transformers neural embeddings (~250MB)
# .\.venv\Scripts\python.exe -m pip install -r backend\requirements-ml.txt

# 3. Build React frontend
cd frontend
npm install
npm run build
cd ..

# 4. Run VeriScan (single-port mode)
$env:PYTHONPATH = "$PWD\backend"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Optional: Enabling Gemini & Tavily (Free Tiers)

Copy `.env.example` to `.env` and populate only what you want:

```env
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-2.5-flash

TAVILY_API_KEY=your_tavily_free_tier_key
```

If left blank, VeriScan runs completely locally using deterministic claim extraction, hybrid BM25 + vector retrieval, deterministic numerical/temporal/entity checks, and local citation auditing.
