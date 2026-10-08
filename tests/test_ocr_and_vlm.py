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
