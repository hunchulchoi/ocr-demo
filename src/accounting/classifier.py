"""
Rule & Keyword based Account Subject Classifier for Receipts.
Maps vendor business categories and line items to accounting subjects.
"""

from typing import Tuple, List
from .schema import AccountSubjectEnum, LineItem


KEYWORD_RULES = {
    AccountSubjectEnum.WELFARE_EXPENSE: [
        "식당", "음식점", "식사", "카페", "커피", "스타벅스", "투썸", "이디야",
        "베이커리", "파리바게뜨", "뚜레쥬르", "식대", "구내식당", "점심", "배달", "요기요", "배달의민족"
    ],
    AccountSubjectEnum.TRAVEL_EXPENSE: [
        "택시", "카카오t", "kakaot", "코레일", "korail", "ktx", "srt", "고속버스",
        "지하철", "주유", "gs칼텍스", "sk에너지", "s-oil", "현대오일뱅크", "주차", "하이패스", "항공"
    ],
    AccountSubjectEnum.SUPPLIES_EXPENSE: [
        "문구", "알파", "오피스디포", "다이소", "소모품", "사무용품", "토너", "복사용지",
        "건전지", "usb", "마우스", "키보드"
    ],
    AccountSubjectEnum.COMMUNICATION_EXPENSE: [
        "우체국", "택배", "로젠택배", "cj대한통운", "한진택배", "통신", "sk텔레콤", "kt", "lg유플러스"
    ],
    AccountSubjectEnum.RENT_EXPENSE: [
        "위워크", "패스트파이브", "공유오피스", "회의실대여", "대관", "주차월정액"
    ],
    AccountSubjectEnum.ENTERTAINMENT_EXPENSE: [
        "골프", "주류", "선물세트", "화환", "경조사"
    ]
}


def classify_account_subject(
    business_name: str,
    business_category: str = "",
    items: List[LineItem] = None
) -> Tuple[AccountSubjectEnum, float]:
    """
    Classify accounting category based on vendor name, category, and purchased items.
    Returns: (AccountSubjectEnum, confidence_score)
    """
    search_text = f"{business_name} {business_category}".lower()
    if items:
        item_names = " ".join([item.name for item in items]).lower()
        search_text += f" {item_names}"

    score_map = {category: 0.0 for category in KEYWORD_RULES}

    for category, keywords in KEYWORD_RULES.items():
        for kw in keywords:
            if kw.lower() in search_text:
                score_map[category] += 1.0

    best_category = AccountSubjectEnum.UNCATEGORIZED
    max_score = 0.0

    for cat, score in score_map.items():
        if score > max_score:
            max_score = score
            best_category = cat

    if max_score >= 2.0:
        confidence = 0.95
    elif max_score == 1.0:
        confidence = 0.85
    else:
        confidence = 0.40
        best_category = AccountSubjectEnum.UNCATEGORIZED

    return best_category, confidence
