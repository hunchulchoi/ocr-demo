"""
Unit tests for Accounting Validation, Classification, and Schemas.
"""

from datetime import datetime
from src.accounting.schema import (
    ReceiptDocument,
    LineItem,
    AccountSubjectEnum,
    ReviewReasonEnum
)
from src.accounting.validator import (
    validate_korean_business_number,
    validate_arithmetic,
    validate_and_audit_receipt
)
from src.accounting.classifier import classify_account_subject


def test_business_number_validation():
    # Valid known dummy checksum BRN
    # 120-81-47521 (Samsung Electronics: 120-81-47521)
    assert validate_korean_business_number("120-81-47521") is True
    assert validate_korean_business_number("1208147521") is True

    # Invalid BRN
    assert validate_korean_business_number("123-45-67890") is False
    assert validate_korean_business_number("0000000000") is False
    assert validate_korean_business_number("short") is False


def test_arithmetic_validation():
    is_valid, delta = validate_arithmetic(10000, 1000, 11000)
    assert is_valid is True
    assert delta == 0

    is_valid, delta = validate_arithmetic(10000, 1000, 12000)
    assert is_valid is False
    assert delta == -1000


def test_classifier():
    # Starbucks -> Welfare
    subject, conf = classify_account_subject("스타벅스 강남점", "커피전문점")
    assert subject == AccountSubjectEnum.WELFARE_EXPENSE
    assert conf >= 0.85

    # Kakao Taxi -> Travel
    subject, conf = classify_account_subject("카카오T 택시", "운수업")
    assert subject == AccountSubjectEnum.TRAVEL_EXPENSE
    assert conf >= 0.85

    # Unknown
    subject, conf = classify_account_subject("알 수 없는 상점", "")
    assert subject == AccountSubjectEnum.UNCATEGORIZED
    assert conf < 0.50


def test_full_receipt_audit_success():
    receipt = ReceiptDocument(
        business_number="120-81-47521",
        business_name="스타벅스 강남대로점",
        business_category="커피전문점",
        transaction_date=datetime.now(),
        supply_amount=10000,
        tax_amount=1000,
        total_amount=11000,
        items=[LineItem(name="아메리카노", total_amount=11000)],
        account_subject=AccountSubjectEnum.WELFARE_EXPENSE,
        confidence_score=0.95
    )

    audited = validate_and_audit_receipt(receipt)
    assert audited.is_arithmetic_valid is True
    assert audited.is_biz_number_valid is True
    assert audited.requires_review is False
    assert len(audited.review_reasons) == 0


def test_full_receipt_audit_with_errors():
    # Arithmetic error + invalid BRN
    receipt = ReceiptDocument(
        business_number="000-00-00000",
        business_name="테스트 매장",
        transaction_date=datetime.now(),
        supply_amount=10000,
        tax_amount=1000,
        total_amount=99999,  # Mismatch!
        account_subject=AccountSubjectEnum.UNCATEGORIZED,
        confidence_score=0.50  # Low confidence!
    )

    audited = validate_and_audit_receipt(receipt)
    assert audited.is_arithmetic_valid is False
    assert audited.is_biz_number_valid is False
    assert audited.requires_review is True
    assert ReviewReasonEnum.ARITHMETIC_MISMATCH in audited.review_reasons
    assert ReviewReasonEnum.INVALID_BIZ_NUMBER in audited.review_reasons
    assert ReviewReasonEnum.LOW_CONFIDENCE in audited.review_reasons
