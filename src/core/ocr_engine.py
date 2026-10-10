"""
Hybrid OCR and Schema-Constrained Extraction Pipeline.
Integrates text detection/recognition with Pydantic schema enforcement.

Recognition backend: Apple Vision framework via pyobjc (macOS only).
Falls back gracefully when unavailable — callers should inspect
``engine_name``/``available`` instead of trusting text output.
"""

import re
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from pydantic import BaseModel
import cv2

from src.accounting.schema import ReceiptDocument, LineItem, AccountSubjectEnum


class OCRTextBox(BaseModel):
    text: str
    confidence: float
    bbox: List[int]  # [x, y, w, h]


# ── Apple Vision backend (macOS) ─────────────────────────────────────

def _load_vision():
    try:
        import Vision  # noqa: F401
        import Quartz  # noqa: F401
        from Foundation import NSData, NSDictionary  # noqa: F401
        return Vision, Quartz, NSData, NSDictionary
    except ImportError:
        return None


class VisionRecognizer:
    """Korean/English text recognition through macOS Vision framework."""

    name = "apple-vision"

    def __init__(self, languages: Optional[List[str]] = None):
        mods = _load_vision()
        if mods is None:
            raise RuntimeError("pyobjc Vision framework not available")
        self._Vision, self._Quartz, self._NSData, self._NSDictionary = mods
        self.languages = languages or ["ko-KR", "en-US"]

    def recognize(self, image: np.ndarray) -> Tuple[List[OCRTextBox], float]:
        """
        Returns (boxes, mean_confidence). Bounding boxes are converted
        from Vision's normalized bottom-left origin to pixel [x, y, w, h].
        """
        ok, buf = cv2.imencode(".png", image)
        if not ok:
            return [], 0.0

        data = self._NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
        ci_image = self._Quartz.CIImage.imageWithData_(data)
        handler = self._Vision.VNImageRequestHandler.alloc().initWithCIImage_options_(
            ci_image, self._NSDictionary.dictionary()
        )
        request = self._Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLanguages_(self.languages)
        request.setRecognitionLevel_(
            self._Vision.VNRequestTextRecognitionLevelAccurate
        )
        request.setUsesLanguageCorrection_(True)
        handler.performRequests_error_([request], None)

        img_h, img_w = image.shape[:2]
        boxes: List[OCRTextBox] = []
        confidences: List[float] = []
        for obs in request.results() or []:
            cand = obs.topCandidates_(1)[0]
            rect = obs.boundingBox()
            x = int(rect.origin.x * img_w)
            y = int((1.0 - rect.origin.y - rect.size.height) * img_h)
            w = int(rect.size.width * img_w)
            h = int(rect.size.height * img_h)
            conf = float(cand.confidence())
            boxes.append(OCRTextBox(text=str(cand.string()), confidence=conf, bbox=[x, y, w, h]))
            confidences.append(conf)

        # Reading order: top-to-bottom
        boxes.sort(key=lambda b: b.bbox[1])
        mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return boxes, mean_conf


# ── Hybrid engine ────────────────────────────────────────────────────

class HybridOCREngine:
    """
    Hybrid OCR engine supporting high-precision text box detection and OCR parsing.
    Uses Apple Vision recognition when available; falls back to
    OpenCV region detection only (no text content) when it is not.
    """

    def __init__(self, lang: str = "korean"):
        self.lang = lang
        try:
            self.recognizer = VisionRecognizer()
        except RuntimeError:
            self.recognizer = None

    @property
    def engine_name(self) -> Optional[str]:
        return self.recognizer.name if self.recognizer else None

    @property
    def available(self) -> bool:
        return self.recognizer is not None

    def recognize_text(self, image: np.ndarray) -> Tuple[str, float, List[OCRTextBox]]:
        """
        Run full text recognition. Returns (raw_text, mean_confidence, boxes).
        Empty results when no recognition backend is installed.
        """
        if self.recognizer is None:
            return "", 0.0, []
        boxes, conf = self.recognizer.recognize(image)
        raw_text = "\n".join(b.text for b in boxes)
        return raw_text, conf, boxes

    def extract_text_boxes(self, image: np.ndarray) -> List[OCRTextBox]:
        """
        Extract text regions and contents from image.
        Uses Vision recognized lines when available, otherwise falls back
        to OpenCV morphological region detection (positions only, empty text).
        """
        if self.recognizer is not None:
            boxes, _ = self.recognizer.recognize(image)
            return boxes

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

        # Morphological gradient to locate text blocks
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: List[OCRTextBox] = []

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w > 20 and h > 10:
                boxes.append(OCRTextBox(
                    text="",  # No recognition backend available
                    confidence=0.0,
                    bbox=[x, y, w, h]
                ))

        boxes.sort(key=lambda b: b.bbox[1])
        return boxes

    # ── Receipt field parsing ────────────────────────────────────────

    _BIZ_NO_RE = re.compile(r"\d{3}[-\s]?\d{2}[-\s]?\d{5}")
    _DATE_RE = re.compile(r"(20\d{2})[.\-/년\s]*(\d{1,2})[.\-/월\s]*(\d{1,2})")
    _AMOUNT_RE = re.compile(r"[\d,]{3,}")
    _LABEL_RES = {
        "supply": re.compile(r"(공급가액?|공급)[^\d]*([\d,]{3,})"),
        "tax": re.compile(r"(부가세|세액|VAT)[^\d]*([\d,]{3,})", re.IGNORECASE),
        "total": re.compile(r"(합계|총액|결제금액|합 계|TOTAL)[^\d]*([\d,]{3,})", re.IGNORECASE),
    }
    _KEY_KEYS = (
        ("supply", "공급"),
        ("tax", "부가세|세액|VAT"),
        ("total", "합계|총액|결제금액|합 계|TOTAL"),
    )
    _FIELD_LINE_RE = re.compile(r"^(공급|부가|세액|합계|총액|결제|사업자|대표|업태|종목|거래|품목|수량|단가)")

    @staticmethod
    def _extract_amount(line: str) -> Optional[int]:
        """Pull the last comma-aware number of 3+ digits from a line."""
        candidates = HybridOCREngine._AMOUNT_RE.findall(line)
        if not candidates:
            return None
        return int(candidates[-1].replace(",", ""))

    def parse_receipt_to_schema(
        self,
        raw_text: str,
        confidence: float = 0.0,
        default_name: Optional[str] = None
    ) -> ReceiptDocument:
        """
        Instructor/Pydantic schema enforcement:
        Parses OCR raw text stream into structured ReceiptDocument.
        Fields that cannot be located are left empty/zero so the audit
        layer flags them for review instead of fabricating values.
        """
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

        biz_no = ""
        biz_name = ""
        amounts: Dict[str, Optional[int]] = {"supply": None, "tax": None, "total": None}
        tx_date = None
        orphan_amounts: List[int] = []
        orphan_labels: List[str] = []

        for line in lines:
            if not biz_no:
                m = self._BIZ_NO_RE.search(line)
                if m:
                    biz_no = m.group(0).replace(" ", "")

            if not biz_name and ("상호" in line or "가맹점" in line or "상 호" in line):
                candidate = line.split(":")[-1].strip() if ":" in line else line
                candidate = re.sub(r"^(상호명?|가맹점명?)\s*", "", candidate).strip()
                # Stop at the first token that starts another field or a number
                name_tokens = []
                for tok in candidate.split():
                    if re.search(r"\d", tok) or re.match(r"^(공급|부가|세액|합계|총액|결제|사업자|대표|업태|종목)", tok):
                        break
                    name_tokens.append(tok)
                biz_name = " ".join(name_tokens) or candidate

            if not tx_date:
                dm = self._DATE_RE.search(line)
                if dm:
                    y, mth, d = dm.groups()
                    tx_date = f"{y}-{int(mth):02d}-{int(d):02d}T00:00:00"

            # Labeled amounts — handles "공급가액 90,910 부가세 9,090 합계 100,000" on one line
            labeled_hit = False
            for key, rx in self._LABEL_RES.items():
                for lm in rx.finditer(line):
                    labeled_hit = True
                    if amounts[key] is None:
                        amounts[key] = int(lm.group(2).replace(",", ""))

            if labeled_hit:
                continue

            amount = self._extract_amount(line)
            if amount is not None:
                # Amount sitting on the same line as its keyword (e.g. "15,000원 합계")
                for key, keys in self._KEY_KEYS:
                    if amounts[key] is None and re.search(keys, line, re.IGNORECASE):
                        amounts[key] = amount
                        break
                else:
                    orphan_amounts.append(amount)
                continue

            # Bare keyword with no number — OCR often separates the label and
            # value columns into different reading-order positions.
            for key, keys in self._KEY_KEYS:
                if re.search(keys, line, re.IGNORECASE):
                    orphan_labels.append(key)
                    break

        # Pair label-only lines with amount-only lines. Receipts place the
        # amount column before/after labels inconsistently, so pair the last
        # N orphan amounts (in order) with the N orphan labels (in order).
        if orphan_labels:
            tail = orphan_amounts[-len(orphan_labels):]
            for key, val in zip(orphan_labels, tail):
                if amounts[key] is None:
                    amounts[key] = val

        # 상호 fallback: top of the receipt is usually the store name
        if not biz_name:
            for line in lines:
                if re.search(r"\d", line) or self._FIELD_LINE_RE.match(line):
                    continue
                biz_name = line
                break

        supply, tax, total = amounts["supply"], amounts["tax"], amounts["total"]

        # Derive missing pieces with the standard 10% VAT assumption
        if total is not None:
            if supply is None and tax is None:
                supply = int(round(total / 1.1))
                tax = total - supply
            elif supply is None and tax is not None:
                supply = total - tax
            elif tax is None and supply is not None:
                tax = total - supply
        elif supply is not None and tax is not None:
            total = supply + tax

        return ReceiptDocument(
            business_number=biz_no,
            business_name=biz_name or (default_name or ""),
            supply_amount=supply or 0,
            tax_amount=tax or 0,
            total_amount=total or 0,
            transaction_date=tx_date or "1970-01-01T00:00:00",
            confidence_score=confidence,
            items=[LineItem(name="기본 결제 품목", total_amount=total)] if total else []
        )
