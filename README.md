# VeriScan — AI Answer Auditor & Evidence Intelligence Platform

> *"The independent verification layer for artificial intelligence."*

VeriScan independently audits AI-generated answers by extracting atomic claims, retrieving grounded evidence across uploaded PDFs/TXTs and optional web sources, running deterministic temporal & numerical consistency checks, auditing cited URLs/references, and computing transparent, calibrated verdicts with exportable PDF and JSON reports.

Designed specifically for **Windows 11, 16 GB RAM, CPU-only** hardware with a **strictly ₹0 total budget** (zero paid APIs, zero billing activation, zero Docker/cloud requirements).

---

## Quick Start (Windows)

Double-click **`start_veriscan.bat`** (or run `.\start_veriscan.ps1` in PowerShell).

It automatically launches the FastAPI backend serving the built React UI at:
**`http://127.0.0.1:8000`**

To run the full automated test suite, double-click **`run_tests.bat`** or run:

```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Key Capabilities

- **Claim Extraction & 6-Way Classification**: Separates factual claims from opinions, predictions, recommendations, questions, and meta-filler — preserving original wording and avoiding duplicate claims.
- **Document Intelligence**: Multi-file PDF, TXT, and MD uploads with PyMuPDF page-level provenance, intelligent overlapping chunking, SHA-256 deduplication, and prompt-injection detection.
- **Hybrid Retrieval**: Combines **BM25 lexical search** with **Qdrant local persistent vector search** via Reciprocal Rank Fusion (RRF). Works offline using lightweight deterministic 384-d embeddings, with optional lazy-loaded CPU `sentence-transformers`.
- **Deterministic Checks**: Verifies dates, years, percentages, scaled numeric quantities, directional trends (increase vs decrease), entity matching, and temporal staleness.
- **8-Class Calibrated Verdicts**: `Supported`, `Refuted`, `Partially Supported`, `Mixed Evidence`, `Misleading`, `Outdated`, `Insufficient Evidence`, and `Not Independently Verifiable`. Missing evidence is never treated as proof of falsehood.
- **Citation Intelligence**: Extracts URLs, DOIs, author-year citations, inline brackets, and local document references. Checks accessibility with SSRF protection and explicitly distinguishes *inaccessible* links (timeout/paywall/403/offline) from *suspected fabricated* placeholder sources.
- **Executive Reporting**: Exports polished PDF reports (ReportLab) and structured JSON audit bundles.
- **Optional Free Integrations**: Supports Google Gemini (`google-genai`) and Tavily Web Search via `.env`, with exponential backoff, timeout handling, rate-limit handling, and graceful fallback to local deterministic mode whenever unavailable.
- **Premium 9-Screen UI**: React + TypeScript + Vite + Tailwind CSS + Lucide + Recharts (Dashboard, New Investigation, Live 7-Stage Pipeline Process, Investigation Results, Claim Detail Drawer, Document Library, Citation Auditor, Investigation History, Settings & Health).

---

## Documentation

- [Setup Guide](docs/SETUP_GUIDE.md)
- [Architecture Overview](docs/ARCHITECTURE.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Testing Report](docs/TESTING_REPORT.md)
- [Troubleshooting Guide](docs/TROUBLESHOOTING.md)

---

## Notice on Synthetic Demo Data

Clicking **"Load Synthetic Demo"** inside the UI (or calling `POST /api/demo/seed`) loads two clearly labeled **`SYNTHETIC DEMO DOCUMENT`** text files and one **`[SYNTHETIC DEMO]`** investigation created solely for local feature verification. All demo records carry explicit `is_synthetic_demo` flags and visible badges.
