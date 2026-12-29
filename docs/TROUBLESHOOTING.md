# VeriScan Troubleshooting Guide

### Port 8000 is already in use
Run uvicorn on another port:
```powershell
$env:PYTHONPATH = "$PWD\backend"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8080
```

### "No indexed local documents or live web search were available"
Upload at least one PDF, TXT, or MD file in **Document Library** (or click **Load Synthetic Demo** on the Dashboard). VeriScan refuses to fabricate evidence when no sources exist.

### PDF shows status `failed`
- Encrypted/password-protected PDFs are unsupported.
- Scanned image-only PDFs contain no extractable text layer (OCR is excluded to keep CPU/RAM footprint minimal).
- Corrupted files are safely rejected without crashing the backend.

### Gemini or Tavily shows "Local Mode / Not Set"
External APIs are strictly optional. To enable them, copy `.env.example` to `.env`, add your free-tier keys, and restart VeriScan. Never commit `.env` to Git.

### Qdrant lock message after abrupt shutdown
If Python is killed hard while Qdrant local storage is open, simply restart VeriScan; if a stale lock remains, delete `data\qdrant\.lock` while the server is stopped. Even if Qdrant fails to lock, VeriScan automatically falls back to its in-memory numpy vector store so investigations keep running.

### Frontend looks blank or outdated after code edits
Rebuild the frontend:
```powershell
cd frontend
npm run build
```
Then refresh `http://127.0.0.1:8000`.
