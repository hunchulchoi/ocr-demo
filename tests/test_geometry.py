"""
Unit tests for OpenCV geometry, Dewarping, Deskewing, and CLAHE.
"""

import numpy as np
import cv2
from src.core.geometry import (
    order_points,
    four_point_transform,
    deskew_image,
    enhance_contrast_clahe,
    preprocess_receipt_pipeline
)


def test_order_points():
    pts = np.array([
        [100, 200],  # BL
        [200, 100],  # TR
        [50, 50],    # TL
        [250, 250]   # BR
    ], dtype="float32")

    ordered = order_points(pts)
    assert np.allclose(ordered[0], [50, 50])    # Top-Left
    assert np.allclose(ordered[1], [200, 100])  # Top-Right
    assert np.allclose(ordered[2], [250, 250])  # Bottom-Right
    assert np.allclose(ordered[3], [100, 200])  # Bottom-Left


def test_four_point_transform():
    # Synthetic white document with black text on black background
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    doc_pts = np.array([
        [50, 50],
        [300, 70],
        [280, 350],
        [40, 320]
    ], dtype="float32")

    warped = four_point_transform(img, doc_pts)
    assert warped is not None
    assert warped.shape[0] > 0 and warped.shape[1] > 0


def test_deskew_image():
    # Create image with horizontal text lines
    img = np.ones((200, 400), dtype=np.uint8) * 255
    cv2.putText(img, "RECEIPT INVOICE", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)

    deskewed, angle = deskew_image(img)
    assert deskewed.shape == img.shape
    # For horizontal text, angle should be near 0
    assert abs(angle) < 5.0


def _tilted_doc(angle_deg: float) -> np.ndarray:
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    for i, y in enumerate(range(40, 380, 30)):
        cv2.putText(img, f"RECEIPT LINE {i:02d} 12345", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def test_deskew_corrects_large_tilts():
    # minAreaRect-based deskew collapsed around 15°; projection-profile
    # sweep must recover the corrective angle for moderate and large tilts.
    for tilt in (8.0, 15.0, -15.0):
        deskewed, angle = deskew_image(_tilted_doc(tilt))
        assert abs(angle - (-tilt)) <= 1.0, f"tilt {tilt} -> {angle}"
        assert deskewed.shape[:2] == (400, 600)


def test_enhance_contrast_clahe():
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    enhanced = enhance_contrast_clahe(img)
    assert enhanced.shape == img.shape


def test_end_to_end_preprocessing_pipeline():
    # Synthetic receipt on table
    canvas = np.zeros((500, 500, 3), dtype=np.uint8)
    # White paper in center
    cv2.rectangle(canvas, (100, 100), (400, 400), (255, 255, 255), -1)
    cv2.putText(canvas, "TOTAL: $50.00", (120, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    processed, meta = preprocess_receipt_pipeline(canvas)
    assert processed is not None
    assert "original_shape" in meta
    assert "deskew_angle" in meta
    assert meta["original_shape"] == (500, 500)
