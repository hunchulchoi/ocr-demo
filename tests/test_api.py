"""
Integration tests for FastAPI endpoints in src/main.py.
"""

from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_root_endpoint():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "DocuEngine AI" in resp.text


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["service"] == "DocuEngine AI"


def test_upload_receipt_image():
    # Synthetic small JPEG bytes
    import cv2
    import numpy as np
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)

    resp = client.post(
        "/api/receipts/upload-image",
        files={"file": ("test_receipt.jpg", buf.tobytes(), "image/jpeg")}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "preprocessing_metadata" in body
    assert "receipt" in body


def test_receipt_audit_and_hitl_flow():
    # 1. Audit invalid receipt (arithmetic error)
    payload = {
        "business_number": "120-81-47521",
        "business_name": "스타벅스 테헤란로점",
        "business_category": "커피전문점",
        "supply_amount": 10000,
        "tax_amount": 1000,
        "total_amount": 15000  # Error!
    }
    audit_resp = client.post("/api/receipts/audit", json=payload)
    assert audit_resp.status_code == 200
    audited = audit_resp.json()
    assert audited["is_arithmetic_valid"] is False
    assert audited["requires_review"] is True

    # 2. Check HITL Queue
    queue_resp = client.get("/api/hitl/queue")
    assert queue_resp.status_code == 200
    items = queue_resp.json()
    assert len(items) >= 1
    review_id = items[0]["review_id"]

    # 3. Resolve HITL item
    resolve_payload = {
        "reviewer": "chief_accountant",
        "notes": "합계 금액 오입력 11,000원으로 수정",
        "corrected_receipt": {
            **audited,
            "total_amount": 11000
        }
    }
    resolve_resp = client.post(f"/api/hitl/resolve/{review_id}", json=resolve_payload)
    assert resolve_resp.status_code == 200
    assert resolve_resp.json()["status"] == "수정승인"

    # 4. Check Metrics
    metric_resp = client.get("/api/hitl/metrics")
    assert metric_resp.status_code == 200
    assert metric_resp.json()["resolved_count"] >= 1


def test_rag_ingest_and_search_flow():
    doc_payload = {
        "doc_id": "test_corp_doc",
        "markdown_content": """# 2026 사업 계획서
차세대 문서 AI 시스템을 개발합니다.

## 핵심 마일스톤
1분기 내에 OCR과 RAG 벤치마크 평가를 완료합니다.
"""
    }
    ingest_resp = client.post("/api/rag/ingest", json=doc_payload)
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["status"] == "success"

    search_resp = client.get("/api/rag/search", params={"query": "마일스톤과 벤치마크 평가", "top_k": 2})
    assert search_resp.status_code == 200
    matches = search_resp.json()["matches"]
    assert len(matches) > 0


def test_benchmark_endpoint():
    resp = client.get("/api/benchmark/run")
    assert resp.status_code == 200
    body = resp.json()
    assert "improvement" in body
    assert "recall@1_gain_pct" in body["improvement"]
