"""
Accounting Schema Definitions for Document Processing.
Strict Pydantic models for extraction, validation, and accounting classification.
"""

from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class AccountSubjectEnum(str, Enum):
    WELFARE_EXPENSE = "복리후생비"      # 식대, 간식, 커피, 회식 등
    TRAVEL_EXPENSE = "여비교통비"       # 택시, KTX, 항공, 대중교통, 주유비, 주차비
    SUPPLIES_EXPENSE = "소모품비"       # 사무용품, 문구, 소모성 비품
    COMMUNICATION_EXPENSE = "통신비"    # 우편, 택배, 전화, 인터넷 요금
    ENTERTAINMENT_EXPENSE = "접대비"    # 고객사 미팅, 선물
    RENT_EXPENSE = "임차료"             # 공유오피스, 대관료
    UNCATEGORIZED = "미분류"            # 수동 검토 필요


class ReviewReasonEnum(str, Enum):
    NONE = "정상"
    ARITHMETIC_MISMATCH = "산술 불일치 (공급가+세액 != 합계)"
    INVALID_BIZ_NUMBER = "사업자등록번호 체크섬 오류"
    LOW_CONFIDENCE = "분류 신뢰도 미달"
    MISSING_REQUIRED_FIELDS = "필수 항목 누락"


class LineItem(BaseModel):
    name: str = Field(description="품목명")
    quantity: Optional[int] = Field(default=1, description="수량")
    unit_price: Optional[int] = Field(default=None, description="단가")
    total_amount: int = Field(description="품목별 공급/결제 금액")


class ReceiptDocument(BaseModel):
    business_number: str = Field(
        description="10자리 사업자등록번호 (포맷: 000-00-00000 또는 10자리 숫자)"
    )
    business_name: str = Field(description="가맹점/공급자 상호명")
    business_category: Optional[str] = Field(default=None, description="가맹점 업종/업태")
    transaction_date: datetime = Field(description="결제 일시")
    supply_amount: int = Field(description="공급가액")
    tax_amount: int = Field(description="부가세(VAT)")
    total_amount: int = Field(description="합계 금액")
    items: List[LineItem] = Field(default_factory=list, description="구매 품목 리스트")
    account_subject: AccountSubjectEnum = Field(
        default=AccountSubjectEnum.UNCATEGORIZED,
        description="추천 회계 계정과목"
    )
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="인식 및 계정 매핑 종합 신뢰도 (0.0 ~ 1.0)"
    )
    is_arithmetic_valid: bool = Field(
        default=False,
        description="공급가액 + 부가세 == 합계금액 정합성 여부"
    )
    is_biz_number_valid: bool = Field(
        default=False,
        description="국세청 사업자등록번호 체크섬 검증 통과 여부"
    )
    requires_review: bool = Field(
        default=False,
        description="Human-in-the-Loop 수동 검토 큐 이관 대상 여부"
    )
    review_reasons: List[ReviewReasonEnum] = Field(
        default_factory=list,
        description="수동 검토 사유 목록"
    )
