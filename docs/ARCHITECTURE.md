# VeriScan Architecture

VeriScan is implemented as a **modular monolith** optimized for single-machine CPU-only execution at ₹0 cost.

## High-Level Flow

```
React + TypeScript + Vite + Tailwind (SPA)
        │  REST JSON (/api/*)
        ▼
FastAPI Backend (Single-Port Serving in Production)
        │
        ├── Security & Input Layer (sanitization, path traversal guard, SSRF guard, prompt-injection defense)
        ├── Document Intelligence (PyMuPDF PDF + TXT/MD → page-level overlapping chunks)
        ├── Hybrid Retrieval Engine
        │     ├── BM25Okapi Lexical Index (pure Python)
        │     └── Qdrant Local Persistent Vector Store (numpy fallback)
        │           └── Lazy EmbeddingService (local 384-d hashed n-gram default; optional SentenceTransformers)
        ├── 7-Stage Investigation Runner (persisted live stage status & timing)
        │     1. Input Validation
        │     2. Claim Extraction (Gemini optional + deterministic local engine)
        │     3. Research Query Generation
        │     4. Evidence Retrieval (local hybrid + optional Tavily)
        │     5. Citation Auditing (URL/DOI/doc/inline extraction, SSRF-safe HTTP check)
        │     6. Evidence Classification (stance, quality, entity, deterministic date/number/trend checks)
        │     7. Verdict Generation (8-class calibrated verdicts + trust score)
        ├── Reporting Engine (ReportLab PDF + structured JSON)
        └── SQLite Database (WAL mode, transactional persistence, cascade deletes)
```

## Storage Layout (`data/`, gitignored)

- `data/veriscan.db` — SQLite database storing documents, chunks, investigations, pipeline stages, claims, evidence items, citations, and runtime settings.
- `data/qdrant/` — Qdrant local disk-persisted vector index.
- `data/uploads/` — Safely stored uploaded PDF/TXT/MD source documents (single-segment sanitized filenames + path boundary enforcement).
- `data/reports/` — Reserved runtime export directory.

## Security Boundaries

- **No secret leakage**: API keys are loaded strictly server-side from `.env` and redacted from logs via `SecretRedactingFilter`.
- **Untrusted document/web content**: Uploaded files are never executed; retrieved passages and HTML are stripped of tags/scripts, checked for prompt-injection patterns, neutralized inside `<untrusted_*>` delimiters before any optional LLM call, and penalized in source quality if flagged.
- **SSRF defense**: `validate_public_url` blocks `localhost`, private RFC1918 ranges, link-local metadata endpoints (`169.254.169.254`), and non-HTTP(S) schemes before and after HTTP redirects.
- **Path traversal defense**: All file writes and deletes pass through `sanitize_filename` and `ensure_within_directory`.
