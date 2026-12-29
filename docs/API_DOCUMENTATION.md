# VeriScan API Documentation

Interactive OpenAPI/Swagger documentation is automatically available when the server runs at:
- **`http://127.0.0.1:8000/docs`**
- **`http://127.0.0.1:8000/redoc`**

## System Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Backend health, DB status, vector/embedding backends, Gemini & Tavily config status |
| `GET` | `/api/stats` | Real dashboard metrics, verdict distribution, daily activity, recent investigations |
| `GET` | `/api/settings` | Non-secret settings view, storage usage, counts |
| `PUT` | `/api/settings` | Update Gemini model preference, URL checks toggle, embedding backend preference |
| `DELETE` | `/api/data/reset` | Permanently delete all local documents, chunks, vectors, and investigations |

## Document Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/documents/upload` | Multipart upload of PDF/TXT/MD files (validates type, size, empty/corrupt safely) |
| `GET` | `/api/documents` | List documents with optional `?search=` filter |
| `GET` | `/api/documents/{doc_id}` | Fetch single document metadata & status |
| `GET` | `/api/documents/{doc_id}/chunks` | Inspect extracted chunks with page numbers & injection flags |
| `POST` | `/api/documents/search` | Hybrid BM25 + vector search across indexed documents |
| `DELETE` | `/api/documents/{doc_id}` | Delete document, SQLite chunks, Qdrant vectors, and stored file |

## Investigation & Citation Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/investigations` | Create investigation and start async 7-stage pipeline (for live UI polling) |
| `POST` | `/api/investigations/sync` | Create and run investigation synchronously until completion |
| `GET` | `/api/investigations` | List/filter history (`?search=`, `?status=`, `?verdict=`) |
| `GET` | `/api/investigations/{inv_id}` | Full investigation detail including stages, claims, evidence, citations |
| `DELETE` | `/api/investigations/{inv_id}` | Cascade-delete investigation and child records |
| `GET` | `/api/investigations/{inv_id}/export/pdf` | Download executive PDF audit report (ReportLab) |
| `GET` | `/api/investigations/{inv_id}/export/json` | Download structured JSON audit report |
| `GET` | `/api/citations` | Cross-investigation citation audit list (`?search=`, `?status=`) |

## Demo Endpoint

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/demo/seed` | Idempotently load clearly labeled synthetic demo docs & sample investigation |
