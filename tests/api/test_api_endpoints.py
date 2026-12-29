"""API endpoint tests covering valid calls, validation errors, document uploads, exports, and demo seeding."""

from conftest import make_simple_pdf_bytes


def test_health_stats_and_settings_endpoints(app_client):
    r = app_client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert body["database_ok"] is True
    assert body["gemini"]["configured"] is False

    s = app_client.get("/api/stats")
    assert s.status_code == 200
    assert s.json()["total_investigations"] == 0

    st = app_client.get("/api/settings")
    assert st.status_code == 200
    upd = app_client.put("/api/settings", json={"gemini_model": "gemini-3.5-flash-lite", "enable_url_checks": False})
    assert upd.status_code == 200
    assert upd.json()["gemini_model"] == "gemini-3.5-flash-lite"
    assert upd.json()["enable_url_checks"] is False


def test_document_upload_search_chunks_and_delete(app_client):
    pdf_bytes = make_simple_pdf_bytes(["Quantum computers in 2024 used 105 qubits in benchmark tests."])
    up = app_client.post(
        "/api/documents/upload",
        files={"files": ("quantum.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 200
    docs = up.json()
    assert len(docs) == 1
    assert docs[0]["status"] == "indexed"
    assert docs[0]["page_count"] == 1
    doc_id = docs[0]["id"]

    # List & chunks
    assert len(app_client.get("/api/documents").json()) == 1
    chunks = app_client.get(f"/api/documents/{doc_id}/chunks").json()
    assert len(chunks) >= 1

    # Hybrid search
    sr = app_client.post("/api/documents/search", json={"query": "105 qubits quantum", "top_k": 5})
    assert sr.status_code == 200
    assert sr.json()["total_hits"] >= 1

    # Delete
    dl = app_client.delete(f"/api/documents/{doc_id}")
    assert dl.status_code == 200
    assert app_client.get(f"/api/documents/{doc_id}").status_code == 404


def test_invalid_upload_and_missing_inputs_rejected(app_client):
    bad_ext = app_client.post(
        "/api/documents/upload",
        files={"files": ("evil.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty_file = app_client.post(
        "/api/documents/upload",
        files={"files": ("empty.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 400

    bad_inv = app_client.post("/api/investigations/sync", json={"question": "a", "ai_answer": "b"})
    assert bad_inv.status_code == 422

    assert app_client.get("/api/investigations/nonexistent_id").status_code == 404


def test_demo_seed_and_report_exports(app_client):
    seed = app_client.post("/api/demo/seed")
    assert seed.status_code == 200
    inv = seed.json()["investigation"]
    inv_id = inv["id"]
    assert inv["is_synthetic_demo"] is True
    assert inv["factual_claims"] >= 3
    assert inv["trust_score"] is not None

    # Idempotency check
    seed2 = app_client.post("/api/demo/seed")
    assert seed2.status_code == 200
    assert seed2.json()["status"] == "already_seeded"

    # Exports
    js_resp = app_client.get(f"/api/investigations/{inv_id}/export/json")
    assert js_resp.status_code == 200
    assert "veriscan-audit-report-v1" in js_resp.text

    pdf_resp = app_client.get(f"/api/investigations/{inv_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")

    # Citations listing & filter
    cits = app_client.get("/api/citations")
    assert cits.status_code == 200
    assert len(cits.json()) >= 1
