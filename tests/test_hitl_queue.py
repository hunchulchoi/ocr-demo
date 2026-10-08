"""
Unit tests for HITL Review Queue Manager.
"""

from datetime import datetime
from src.accounting.schema import ReceiptDocument, AccountSubjectEnum, ReviewReasonEnum
from src.accounting.hitl_queue import HITLQueueManager, QueueStatusEnum


def test_hitl_enqueue_clean_receipt():
    mgr = HITLQueueManager()
    valid_receipt = ReceiptDocument(
        business_number="120-81-47521",
        business_name="정상 가맹점",
        transaction_date=datetime.now(),
        supply_amount=10000,
        tax_amount=1000,
        total_amount=11000,
        account_subject=AccountSubjectEnum.WELFARE_EXPENSE,
        confidence_score=0.90
    )

    item = mgr.enqueue(valid_receipt)
    assert item is None
    assert len(mgr.list_pending()) == 0


def test_hitl_enqueue_and_resolve_flow():
    mgr = HITLQueueManager()
    # Problematic receipt: Arithmetic mismatch
    flawed_receipt = ReceiptDocument(
        business_number="120-81-47521",
        business_name="오류 가맹점",
        transaction_date=datetime.now(),
        supply_amount=10000,
        tax_amount=1000,
        total_amount=12000,  # Wrong total!
        confidence_score=0.90
    )

    item = mgr.enqueue(flawed_receipt)
    assert item is not None
    assert item.status == QueueStatusEnum.PENDING
    assert ReviewReasonEnum.ARITHMETIC_MISMATCH in item.original_reasons
    assert len(mgr.list_pending()) == 1

    # Human reviewer corrects the total amount
    corrected_receipt = flawed_receipt.model_copy(update={"total_amount": 11000})
    resolved = mgr.resolve(
        review_id=item.review_id,
        updated_receipt=corrected_receipt,
        reviewer="admin_auditor",
        notes="수타 오타 정정"
    )

    assert resolved.status == QueueStatusEnum.RESOLVED
    assert resolved.receipt.is_arithmetic_valid is True
    assert resolved.reviewer == "admin_auditor"
    assert len(mgr.list_pending()) == 0


def test_hitl_rejection_and_metrics():
    mgr = HITLQueueManager()
    unreadable = ReceiptDocument(
        business_number="000-00-00000",
        business_name="",
        transaction_date=datetime.now(),
        supply_amount=0,
        tax_amount=0,
        total_amount=0,
        confidence_score=0.1
    )

    item = mgr.enqueue(unreadable)
    assert item is not None

    mgr.reject(item.review_id, reviewer="auditor_1", reason="완전 훼손 영수증 판독 불가")
    assert mgr.get(item.review_id).status == QueueStatusEnum.REJECTED

    metrics = mgr.get_metrics()
    assert metrics["total_enqueued"] == 1
    assert metrics["pending_count"] == 0
    assert metrics["rejected_count"] == 1
    assert metrics["reason_breakdown"][ReviewReasonEnum.INVALID_BIZ_NUMBER.value] >= 1
