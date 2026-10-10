"""
Geometry and Preprocessing Pipeline for Document/Receipt Images.
Implements OpenCV-based Dewarping, Deskewing, and Image Enhancement.
"""

from typing import Tuple, Optional
import numpy as np
import cv2


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order coordinates clockwise:
    [top-left, top-right, bottom-right, bottom-left]
    """
    rect = np.zeros((4, 2), dtype="float32")

    # top-left has the smallest sum; bottom-right has the largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # top-right has the smallest difference; bottom-left has the largest difference
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Dewarp a quadrangular ROI into a top-down orthogonal perspective view.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # Calculate width of the new warped image
    width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    max_width = max(int(width_a), int(width_b))

    # Calculate height of the new warped image
    height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    max_height = max(int(height_a), int(height_b))

    # Guard against invalid zero-dimension bounding boxes
    max_width = max(max_width, 10)
    max_height = max(max_height, 10)

    # Destination points for orthogonal view
    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    transform_matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, transform_matrix, (max_width, max_height))
    return warped


def detect_document_contour(
    image: np.ndarray,
    min_area_ratio: float = 0.15
) -> Optional[np.ndarray]:
    """
    Detect the 4-corner boundary contour of a document/receipt in an image.
    Returns 4-point numpy array or None if no distinct quadrilateral is found.
    """
    orig_h, orig_w = image.shape[:2]
    total_area = orig_h * orig_w

    # Downscale for faster edge processing
    scale = 800.0 / max(orig_h, orig_w)
    if scale < 1.0:
        resized = cv2.resize(image, (int(orig_w * scale), int(orig_h * scale)))
    else:
        resized = image.copy()
        scale = 1.0

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(resized.shape) == 3 else resized
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 200)

    # Dilate edges to close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edged, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for c in contours:
        area = cv2.contourArea(c)
        if area / (resized.shape[0] * resized.shape[1]) < min_area_ratio:
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            # Rescale points back to original image size
            pts = approx.reshape(4, 2).astype("float32") / scale
            return pts

    # Fallback: brightness mask — assume the document is the brightest large
    # region (white paper on a darker desk). Catches steep rotations where
    # Canny edge contours fragment too much for a clean 4-point approx.
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if mask_contours:
        largest = max(mask_contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / (resized.shape[0] * resized.shape[1])
        # >0.95 means the document already fills the frame — nothing to dewarp
        if min_area_ratio <= area_ratio <= 0.95:
            box = cv2.boxPoints(cv2.minAreaRect(largest))
            return (box / scale).astype("float32")

    return None


def _rotate(image: np.ndarray, angle: float, border_mode=cv2.BORDER_REPLICATE) -> np.ndarray:
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=border_mode)


def deskew_image(image: np.ndarray, max_angle: float = 30.0) -> Tuple[np.ndarray, float]:
    """
    Detect rotational tilt by maximizing the variance of the horizontal
    projection profile — text rows produce sharp peaks only when the page
    is level. Robust well beyond the ~10° range where the previous
    minAreaRect heuristic collapsed.
    Returns: (deskewed_image, rotation_angle_deg)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    # Downscale for a fast sweep, then isolate dark text with a LOCAL adaptive
    # threshold — global Otsu swallows uniform mid-gray backgrounds (e.g. a desk)
    # as "ink" and flattens the projection profile.
    h, w = gray.shape[:2]
    scale = 600.0 / max(h, w)
    small_gray = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray
    small = cv2.adaptiveThreshold(
        small_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        35, 10
    )

    if np.count_nonzero(small) < 50:
        return image, 0.0

    def projection_variance(ang: float) -> float:
        rotated = _rotate(small, ang, border_mode=cv2.BORDER_CONSTANT)
        return float(rotated.sum(axis=1).var())

    # Coarse sweep over the plausible tilt range, then a fine pass
    coarse = np.arange(-max_angle, max_angle + 0.5, 0.5)
    best = max(coarse, key=projection_variance)
    fine = np.arange(best - 0.5, best + 0.55, 0.1)
    angle = float(max(fine, key=projection_variance))

    # Ignore sub-pixel noise jitter
    if abs(angle) < 0.2:
        return image, 0.0

    return _rotate(image, angle), round(angle, 2)


def enhance_contrast_clahe(image: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to normalize uneven shadows, creases, and lighting variations.
    """
    if len(image.shape) == 3:
        # Convert to LAB color space and equalize L channel
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l)
        enhanced_lab = cv2.merge((l_eq, a, b))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)


def preprocess_receipt_pipeline(image: np.ndarray) -> Tuple[np.ndarray, dict]:
    """
    End-to-end geometry preprocessing pipeline:
    1. Contour detection -> 4-point Dewarping (if quadrilateral found)
    2. Orientation Deskewing
    3. Shadow & lighting CLAHE contrast normalization
    Returns: (processed_image, audit_metadata)
    """
    meta = {
        "dewarped": False,
        "deskew_angle": 0.0,
        "original_shape": image.shape[:2]
    }

    # Step 1: Dewarping
    doc_pts = detect_document_contour(image)
    if doc_pts is not None:
        processed = four_point_transform(image, doc_pts)
        meta["dewarped"] = True
    else:
        processed = image.copy()

    # Step 2: Deskewing
    processed, angle = deskew_image(processed)
    meta["deskew_angle"] = round(angle, 2)

    # Step 3: Enhancement
    processed = enhance_contrast_clahe(processed)
    meta["final_shape"] = processed.shape[:2]

    return processed, meta
