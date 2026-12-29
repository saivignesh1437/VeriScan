# VeriScan Testing & Verification Report

**Environment**: Windows 11 · Python 3.12.10 · Node.js v24.19.0 · CPU-only · 16 GB RAM · Strictly ₹0 budget  
**External API Keys**: `GEMINI_API_KEY=UNSET`, `TAVILY_API_KEY=UNSET`

---

## Summary by Status

| Status | Count | Notes |
|--------|-------|-------|
| **Passed** | 38 | Unit, Integration, API, Failure Resilience, Security |
| **Failed** | 0 | All 3 initially failing tests diagnosed, fixed at root cause, and retested |
| **Skipped** | 2 | Live Gemini & Live Tavily tests explicitly skipped (no credentials configured) |
| **Blocked by external dependency** | 0 | Core app runs fully offline in local mode |

*(Mocked tests are never reported as live external verification.)*

---

## Defects Found & Fixed During Autonomous QA

| # | Test / Check | Root Cause | Fix Applied | Retest Result |
|---|--------------|------------|-------------|---------------|
| 1 | `test_classify_all_six_categories` | `_META_FILLER_RE` had trailing `\b` after comma-terminated phrases (`sure,`, `overall,`, `certainly,`), causing regex mismatch on `"Sure, here is..."`. | Replaced trailing `\b` with `(?=\s\|$|[.,!])` in `backend/app/services/claim_extractor.py`. | **Passed** |
| 2 | `test_percentage_match_and_mismatch` | `_PCT_RE` had trailing `\b` after non-word `%`, preventing match when `%` preceded space or punctuation. | Changed regex to `\b(\d+(?:\.\d+)?)\s*(?:%\|percent\b\|per\s+cent\b)` in `backend/app/services/checks.py`. | **Passed** |
| 3 | Live smoke test (Claim #1 false `misleading` & Claim #5 missed factual verb) | Deterministic checks ran across entire multi-sentence chunks (mixing unrelated percentages/trends from other sentences), and `_FACTUAL_SIGNAL_RE` missed declarative past-tense verbs like `eliminated`. | Scoped deterministic checks and entity matching to the best-matching sentence inside each chunk in `evidence_analyzer.py`, and expanded `_FACTUAL_SIGNAL_RE` in `claim_extractor.py`. | **Passed** (10/10 accurate demo verdicts) |
| 4 | Frontend Vite build | `@vitejs/plugin-react` was missing from `frontend/package.json` `devDependencies`. | Added and installed `@vitejs/plugin-react@^4.3.4`; `tsc -b && vite build` succeeded cleanly. | **Passed** |
| 5 | `test_full_pdf_to_verdict_pipeline_integration` | Test helper `make_simple_pdf_bytes` used single-line `insert_text`, clipping the second sentence off the right edge of the generated PDF. | Switched helper to word-wrapping `insert_textbox` in `tests/conftest.py`. | **Passed** |

---

## Executed Test Suite Breakdown

### Level 1 — Unit Tests (`tests/unit/`)
- **Security & Validation** (7/7 Passed): secret redaction, filename sanitization/path traversal, extension allowlist, directory boundary guard, prompt-injection detection & neutralization, SSRF private/loopback/metadata IP blocking, control-char stripping.
- **Document Parser & Chunking** (5/5 Passed): multi-page PDF page provenance, TXT form-feed paging, empty TXT rejection, corrupted PDF rejection, prompt-injection chunk flagging.
- **Retrieval (BM25 + Vector + Qdrant)** (2/2 Passed): BM25Okapi ranking accuracy, Qdrant local persistence + hybrid RRF retrieval.
- **Claim Extraction** (2/2 Passed): 6-way statement classification, deduplication & original wording preservation.
- **Deterministic Checks** (4/4 Passed): percentage match/mismatch, date discrepancy, directional trend contradiction, scaled numeric quantity match (`$2 billion` == `$2,000 million`).
- **Evidence Analysis & Verdicts** (4/4 Passed): supporting vs refuted stances, missing evidence → `insufficient_evidence` (never false), opinion → `not_independently_verifiable`, trust score excludes non-verifiable statements.
- **Citation Auditor & Reporting** (3/3 Passed): URL/DOI/author-year/document_ref/inline extraction, inaccessible vs suspected fabricated distinction, ReportLab PDF (`%PDF`) & JSON export.

### Level 2 — Integration Tests (`tests/integration/`)
- `test_database_cascade_delete_and_settings` — **Passed**
- `test_full_pdf_to_verdict_pipeline_integration` — **Passed** (PDF → PyMuPDF → chunk → Qdrant + BM25 → 7-stage pipeline → verdicts)

### Level 3 — API Tests (`tests/api/`)
- `test_health_stats_and_settings_endpoints` — **Passed**
- `test_document_upload_search_chunks_and_delete` — **Passed**
- `test_invalid_upload_and_missing_inputs_rejected` — **Passed** (400/422/404 validation)
- `test_demo_seed_and_report_exports` — **Passed** (idempotent demo seed, PDF & JSON download, citations endpoint)

### Level 4 — External Service Tests (`tests/external/`)
- `test_live_gemini_structured_json` — **SKIPPED** (`GEMINI_API_KEY` not set — live Gemini test **not executed**).
- `test_live_tavily_search` — **SKIPPED** (`TAVILY_API_KEY` not set — live Tavily test **not executed**).

### Level 7 — Failure Resilience Tests (`tests/failure/`)
- `test_gemini_rate_limit_and_503_gracefully_fallback[429]` — **Passed**
- `test_gemini_rate_limit_and_503_gracefully_fallback[503]` — **Passed**
- `test_gemini_malformed_json_parser` — **Passed**
- `test_tavily_outage_preserves_investigation` — **Passed**
- `test_corrupted_pdf_upload_records_failed_status_without_crashing` — **Passed**

### Live HTTP Smoke Verification
- `GET /` (built React SPA): **HTTP 200** (`VeriScan` shell served cleanly)
- `GET /api/health`: `healthy`, `database_ok=true`, `vector_store_backend=qdrant_local`, `embedding_backend=local-hashed-ngram`
- `POST /api/demo/seed`: **Trust Score 64.3/100**, 10 extracted statements (7 factual, 1 opinion, 1 prediction, 1 recommendation), 10/10 accurate verdicts
- `GET /api/investigations/{id}/export/pdf`: **HTTP 200**, `10,995 bytes`, valid `%PDF` header
- `GET /api/investigations/{id}/export/json`: **HTTP 200**, `87,939 bytes`, valid JSON report

### Level 5 & 6 — Browser UI & End-to-End QA (Completed via Browser Subagent)
Verified live at `http://127.0.0.1:8000` (desktop `1440×900` and narrow viewport `653×659`):
- **Dashboard**: VeriScan branding, 4 live KPI cards, Verdict Distribution & Evidence Activity Recharts graphs, Recent Investigations, Active Engine Stack — **PASS**
- **Investigation Results & Claim Detail Drawer**: Trust Score `64.3/100`, verdict bar & filter pills (`Refuted: 2` → 2 rows, `All`), inline passage expansion, Claim #2 Detail Drawer with deterministic checks (`95% vs 73%`, `Δ=22.00pp`) & contradictory excerpt — **PASS**
- **Citation Audit Tab**: Both `https://example.com/2099/fake-energy-report` (`Suspected Fabricated`) and `SYNTHETIC_2025_Global_Renewable_Grid_Brief.txt` (`Local Library Match`) — **PASS**
- **Pipeline Log (7-Stage View)**: All 7 stages completed with persisted millisecond timings — **PASS**
- **Document Library & Hybrid Search**: Indexed status/pages/chunks, `"India 24.5 GW"` search returned `SYNTHETIC_2025_Global_Renewable_Grid_Brief.txt p.1` (`hybrid`), chunk inspector modal — **PASS**
- **Citation Auditor (Sidebar)**: List & status filter dropdown — **PASS**
- **Investigation History**: Search, status filter, and verdict filter — **PASS**
- **Settings & Health**: API key statuses (`Not Set`), `qdrant_local`, `local-hashed-ngram`, disk usage (`198.5 KB`), Gemini model dropdown — **PASS**
- **End-to-End New Investigation Flow**: `Insert Sample Input` → `Initiate Investigation` → live 7-stage completion → Results (`inv_47c4f8e6ad8e`, Trust Score `50.0/100`, 5 claims) — **PASS**
- **Console Errors / Failed Requests**: `0` console errors, `0` failed network requests.
- **Polish Fixes Applied & Rebuilt**: Widened Verdict Distribution Y-axis (`125` → `148`), deduplicated Citation URL display line, and added `role="dialog"`, `aria-modal="true"`, and close button `aria-label` to Document Library chunk modal.

---

## Remaining Limitations (Honest Assessment)
- **Live Gemini & Tavily integrations** were **not executed** against real external endpoints because `GEMINI_API_KEY` and `TAVILY_API_KEY` are not configured in this environment. Only local mode and mocked failure tests (`429`, `503`, malformed JSON, outage) were executed.
- **Local deterministic verification mode** uses rule-based claim extraction, sentence-focused lexical/entity/numeric/date/negation checks, and deterministic 384-d hashed n-gram vectors. Subtle paraphrases, implied contradictions, or scanned image-only PDFs (no OCR) require human review or optional Gemini / `sentence-transformers` setup.
- **Production deployment hardening** (multi-user authentication, HTTPS reverse proxy, rate limiting, automated backups) is out of scope for this local ₹0 single-user MVP.
