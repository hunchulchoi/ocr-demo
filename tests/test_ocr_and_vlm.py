"""
Unit tests for Hybrid OCR Engine and Local VLM Captioner.
"""

import numpy as np
import cv2
from src.core.ocr_engine import HybridOCREngine
from src.rag_engine.vlm_captioner import LocalVLMCaptioner


def test_ocr_engine_text_boxes_and_schema_parsing():
    engine = HybridOCREngine()

    # Synthetic receipt image with 2 lines of text
    img = np.ones((200, 300, 3), dtype=np.uint8) * 255
    cv2.putText(img, "STORE NAME", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "TOTAL: 11000", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    boxes = engine.extract_text_boxes(img)
    assert len(boxes) >= 1

    # Schema parsing
    raw_ocr = """
    상호명: 스타벅스 역삼역점
    사업자번호: 120-81-47521
    결제금액 합계: 11000
    """
    receipt = engine.parse_receipt_to_schema(raw_ocr)
    assert receipt.business_name == "스타벅스 역삼역점"
    assert receipt.business_number == "120-81-47521"
    assert receipt.total_amount == 11000
    assert receipt.supply_amount + receipt.tax_amount == 11000


def test_parse_receipt_comma_and_single_line_amounts():
    engine = HybridOCREngine()

    # All three labeled amounts on one line — typical OCR output
    one_liner = engine.parse_receipt_to_schema(
        "상호: 테스트상회 공급가액 90,910 부가세 9,090 합계 100,000"
    )
    assert one_liner.business_name == "테스트상회"
    assert one_liner.supply_amount == 90910
    assert one_liner.tax_amount == 9090
    assert one_liner.total_amount == 100000

    # Label on its own line, amount on the next
    split = engine.parse_receipt_to_schema("합계\n42,000원")
    assert split.total_amount == 42000
    assert split.supply_amount + split.tax_amount == 42000


def test_parse_receipt_empty_text_is_honest():
    # No OCR text: fields must come back empty/zero so the audit layer
    # flags them, rather than fabricated placeholder values.
    engine = HybridOCREngine()
    receipt = engine.parse_receipt_to_schema("")
    assert receipt.business_number == ""
    assert receipt.business_name == ""
    assert receipt.total_amount == 0


def test_vision_recognize_text_boxes():
    engine = HybridOCREngine()
    if not engine.available:
        import pytest
        pytest.skip("Apple Vision OCR backend not installed on this platform")

    img = np.ones((200, 600, 3), dtype=np.uint8) * 255
    cv2.putText(img, "STORE NAME ABC", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(img, "TOTAL 11000", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    text, conf, boxes = engine.recognize_text(img)
    assert conf > 0.5
    assert len(boxes) >= 1
    assert "STORE" in text


def test_local_vlm_captioner():
    captioner = LocalVLMCaptioner()

    # Synthetic chart image
    chart = np.zeros((150, 200, 3), dtype=np.uint8)
    b64 = captioner.encode_image_base64(chart)
    assert len(b64) > 0

    summary = captioner.summarize_visual_element(chart, caption_context="분기별 성장률 그래프")
    assert summary["model"] == "qwen2-vl:7b"
    assert "분기별 성장률 그래프" in summary["visual_summary"]
    assert summary["confidence"] >= 0.8
