"""
Validation logic for financial and accounting document integrity.
Includes Korean Business Registration Number (BRN) checksum and arithmetic reconciliation.
"""

import re
from typing import Tuple, List
from .schema import ReceiptDocument, ReviewReasonEnum


def clean_business_number(brn: str) -> str:
    """Strip hyphens, spaces, and non-numeric characters from BRN."""
    return re.sub(r"[^\d]", "", brn)


def validate_korean_business_number(brn: str) -> bool:
    """
    Validate 10-digit Korean Business Registration Number (사업자등록번호).
    Algorithm:
      Weights = [1, 3, 7, 1, 3, 7, 1, 3, 5]
      Sum = Sum(d_i * w_i) for i in 0..7
      plus floor((d_8 * 5) / 10) + (d_8 * 5) % 10
      Remainder = (10 - (Sum % 10)) % 10
      Check digit == d_9
    """
    digits_str = clean_business_number(brn)
    if len(digits_str) != 10:
        return False

    # All-zero or dummy sequences are not valid registration numbers
    if digits_str == "0000000000" or digits_str.startswith("000"):
        return False

    try:
        digits = [int(c) for c in digits_str]
    except ValueError:
        return False

    weights = [1, 3, 7, 1, 3, 7, 1, 3, 5]
    total_sum = sum(digits[i] * weights[i] for i in range(8))

    # 9th digit special handling with weight 5
    d8_weighted = digits[8] * 5
    total_sum += (d8_weighted // 10) + (d8_weighted % 10)

    calculated_checksum = (10 - (total_sum % 10)) % 10
    return calculated_checksum == digits[9]


def validate_arithmetic(
    supply_amount: int, tax_amount: int, total_amount: int
) -> Tuple[bool, int]:
    """
    Validate that: supply_amount + tax_amount == total_amount.
    Returns: (is_valid, delta) where delta is (supply + tax) - total.
    """
    expected_total = supply_amount + tax_amount
    delta = expected_total - total_amount
    is_valid = (delta == 0)
    return is_valid, delta


def validate_and_audit_receipt(
    receipt: ReceiptDocument,
    confidence_threshold: float = 0.85
) -> ReceiptDocument:
    """
    Perform full audit on ReceiptDocument:
    1. Check BRN validness
    2. Check Arithmetic integrity
    3. Check Confidence Score against threshold
    4. Mark review_required and append reasons if needed
    """
    reasons: List[ReviewReasonEnum] = []

    # 1. BRN Validation
    is_brn_valid = validate_korean_business_number(receipt.business_number)
    receipt.is_biz_number_valid = is_brn_valid
    if not is_brn_valid:
        reasons.append(ReviewReasonEnum.INVALID_BIZ_NUMBER)

    # 2. Arithmetic Validation
    is_arithmetic_valid, _ = validate_arithmetic(
        receipt.supply_amount, receipt.tax_amount, receipt.total_amount
    )
    receipt.is_arithmetic_valid = is_arithmetic_valid
    if not is_arithmetic_valid:
        reasons.append(ReviewReasonEnum.ARITHMETIC_MISMATCH)

    # 3. Confidence Score Threshold
    if receipt.confidence_score < confidence_threshold:
        reasons.append(ReviewReasonEnum.LOW_CONFIDENCE)

    # 4. Mandatory Fields Check
    if not receipt.business_name or receipt.total_amount <= 0:
        reasons.append(ReviewReasonEnum.MISSING_REQUIRED_FIELDS)

    # Final Decision
    receipt.review_reasons = reasons
    receipt.requires_review = len(reasons) > 0

    return receipt
