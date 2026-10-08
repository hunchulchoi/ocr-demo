"""
Human-in-the-Loop (HITL) Review Queue Manager for Accounting Pipeline.
Manages receipts failing validation or confidence thresholds for manual auditing.
"""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
import uuid
from pydantic import BaseModel, Field

from .schema import ReceiptDocument, ReviewReasonEnum
from .validator import validate_and_audit_receipt


class QueueStatusEnum(str, Enum):
    PENDING = "대기중"
    RESOLVED = "수정승인"
    REJECTED = "반려"


class ReviewItem(BaseModel):
    review_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    status: QueueStatusEnum = Field(default=QueueStatusEnum.PENDING)
    receipt: ReceiptDocument
    original_reasons: List[ReviewReasonEnum] = Field(default_factory=list)
    reviewer: Optional[str] = None
    reviewer_notes: Optional[str] = None


class HITLQueueManager:
    """
    In-memory / Persistent Review Queue for managing exception receipts.
    Supports auditing, status lifecycle, resolution, and metric reporting.
    """

    def __init__(self):
        self._queue: Dict[str, ReviewItem] = {}

    def enqueue(self, receipt: ReceiptDocument) -> Optional[ReviewItem]:
        """
        Audit receipt and automatically enqueue if review is required.
        Returns ReviewItem if enqueued, or None if the receipt passed audit cleanly.
        """
        audited = validate_and_audit_receipt(receipt)
        if not audited.requires_review:
            return None

        item = ReviewItem(
            receipt=audited,
            original_reasons=list(audited.review_reasons)
        )
        self._queue[item.review_id] = item
        return item

    def get(self, review_id: str) -> Optional[ReviewItem]:
        return self._queue.get(review_id)

    def list_pending(self) -> List[ReviewItem]:
        return [
            item for item in self._queue.values()
            if item.status == QueueStatusEnum.PENDING
        ]

    def list_all(self) -> List[ReviewItem]:
        return list(self._queue.values())

    def resolve(
        self,
        review_id: str,
        updated_receipt: ReceiptDocument,
        reviewer: str,
        notes: str = ""
    ) -> ReviewItem:
        """
        Reviewer corrects the fields and re-validates. If valid, marks as RESOLVED.
        """
        item = self._queue.get(review_id)
        if not item:
            raise KeyError(f"Review item {review_id} not found.")

        # Re-audit corrected receipt
        re_audited = validate_and_audit_receipt(updated_receipt)
        item.receipt = re_audited
        item.status = QueueStatusEnum.RESOLVED
        item.reviewer = reviewer
        item.reviewer_notes = notes
        item.updated_at = datetime.now()

        return item

    def reject(
        self,
        review_id: str,
        reviewer: str,
        reason: str
    ) -> ReviewItem:
        """
        Reject fraudulent or unreadable receipt.
        """
        item = self._queue.get(review_id)
        if not item:
            raise KeyError(f"Review item {review_id} not found.")

        item.status = QueueStatusEnum.REJECTED
        item.reviewer = reviewer
        item.reviewer_notes = reason
        item.updated_at = datetime.now()

        return item

    def get_metrics(self) -> dict:
        """
        Calculate auditing metrics for operational reporting.
        """
        total = len(self._queue)
        pending = sum(1 for i in self._queue.values() if i.status == QueueStatusEnum.PENDING)
        resolved = sum(1 for i in self._queue.values() if i.status == QueueStatusEnum.RESOLVED)
        rejected = sum(1 for i in self._queue.values() if i.status == QueueStatusEnum.REJECTED)

        # Reason frequency
        reason_counts: Dict[str, int] = {}
        for item in self._queue.values():
            for r in item.original_reasons:
                reason_counts[r.value] = reason_counts.get(r.value, 0) + 1

        return {
            "total_enqueued": total,
            "pending_count": pending,
            "resolved_count": resolved,
            "rejected_count": rejected,
            "resolution_rate": round(resolved / total, 2) if total > 0 else 0.0,
            "reason_breakdown": reason_counts
        }
