# [PRD] 엔터프라이즈 멀티모달 문서 지능(IDP) & RAG·회계 자동화 파이프라인
**Enterprise Multimodal Intelligent Document Processing (IDP) & RAG/Accounting Pipeline**

| 항목 | 내용 |
| :--- | :--- |
| **문서 버전** | v1.0.0 |
| **작성 일자** | 2026-10-08 |
| **상태** | Draft / Review Ready |
| **프로젝트 식별자** | `OCR_MASTER` (`OCRMASTER`) |
| **타겟 도메인** | 핀테크/ERP 회계 자동화 & 엔터프라이즈 LLM/RAG 지식 인프라 |

---

## 1. 개요 및 목적 (Executive Summary)

### 1.1 배경 및 문제 정의
기업 환경에서 생성·유통되는 비정형 문서는 크게 **[트랜잭션/재무 증빙]**(영수증, 세금계산서, 간이영수증)과 **[지식/비정형 보고서]**(다단 PDF, 사업보고서, 기술규격서)로 양분됩니다.
현재 엔터프라이즈 환경은 두 영역 모두에서 심각한 병목을 겪고 있습니다:
1. **증빙 처리의 비효율 및 오류**: 구겨짐·기울어짐 등으로 인한 OCR 오인식, 복잡한 계정과목(복리후생비, 여비교통비 등)을 수작업으로 분개하는 데 드는 막대한 인건비와 입력 실수.
2. **RAG 파이프라인의 정보 단절(Information Loss)**: Naive PyPDF 파서 사용 시 다단(Multi-column) 문서의 읽기 순서 왜곡, 병합 셀(Merged Cells) 표 파괴, 차트/도표 시각 데이터 누락으로 인한 RAG 답변 신뢰도 급감.
3. **AI 환각(Hallucination)에 대한 무방비**: 단순 LLM 파싱 결과에 산술 검증이나 신뢰도 기반 검토 큐(HITL)가 부재하여 프로덕션 도입 실패.

### 1.2 제품 비전 (Product Vision)
> **"단일 공통 문서 AI 코어 엔진을 통해 물리적 왜곡을 보정하고 시각/구조 정보를 완벽 보존하여, [회계 무결성 분개]와 [고정밀 RAG 지식 검색]을 동시에 완결하는 기업용 IDP 파이프라인 솔루션"**

---

## 2. 사용자 페르소나 및 핵심 유즈케이스

### 2.1 페르소나
- **재무/회계 실무자 (Finance Manager)**:
  - 매월 말 수백~수천 장의 지출 증빙을 수기 검표하고 ERP에 분개 입력하는 반복 업무를 자동화하고, 이상치/불일치 건만 선별 검토하고 싶음.
- **사내 AI/RAG 시스템 엔지니어 (AI/ML Engineer)**:
  - 사내 복합 보고서(표, 차트, 다단 텍스트 혼재)를 정보 유실 없이 벡터화하여 사내 챗봇/검색 시스템의 검색 재현율(Recall)을 획기적으로 높이고 싶음.
- **포트폴리오 기술 평가자 (Tech Recruiter / Lead Architect)**:
  - 단순 OCR API 호출 수준을 넘어선 기하학적 전처리, 비즈니스 도메인 규칙 산술 검증, HITL 큐 설계, 정량적 RAG 벤치마크 지표까지 엔드투엔드로 구현된 시스템 아키텍처 역량을 확인하고자 함.

---

## 3. 시스템 아키텍처 및 데이터 흐름

```mermaid
flowchart TD
    subgraph IN["1. 문서 입력 (Ingestion)"]
        A1["종이/전자 영수증 · 계산서"]
        A2["복합 PDF / 연구·사업 보고서"]
    end

    subgraph CORE["2. 공통 IDP 코어 (Universal Core Engine)"]
        B1["OpenCV 전처리 & 기하학 보정\n(Dewarping / Deskewing / CLAHE)"]
        B2["문서 레이아웃 분석 (DLA)\n(Docling / Marker / LayoutLM)"]
        B3["하이브리드 인식 (Hybrid OCR & VLM)\n- 텍스트/숫자: PaddleOCR / Surya\n- 차트/도표 캡셔닝: Qwen2-VL"]
        B4["구조화 스키마 강제\n(Pydantic / Instructor)"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph TRACK_A["3. Track A: 회계 분개 파이프라인"]
        C1["핵심 메타데이터 추출\n(사업자번호, 일시, 품목, 금액)"]
        C2["산술 정합성 검증\n(공급가 + 세액 == 합계)"]
        C3["계정과목 자동 분류\n(업종/품목 임베딩 & 룰)"]
        C4{"Confidence Score\n& 산술 검증 통과?"}
        C5["자동 ERP 분개 완료\n(PostgreSQL / DuckDB)"]
        C6["Human-in-the-Loop (HITL)\n수동 검토 큐"]
        C1 --> C2 --> C3 --> C4
        C4 -- Yes --> C5
        C4 -- No --> C6
    end

    subgraph TRACK_B["4. Track B: RAG 고정밀 구조화 엔진"]
        D1["다단 Reading Order 복원\n& 병합 표 TSR (HTML/Markdown)"]
        D2["계층형 문맥 보존 시맨틱 청킹\n(H1>H2>H3 Breadcrumb Injection)"]
        D3["벡터 임베딩 & 지식 스토리지\n(LanceDB / Parquet)"]
        D4["정량 벤치마크 평가\n(Recall@K / NDCG@K 실측)"]
        D1 --> D2 --> D3 --> D4
    end

    IN --> CORE
    B4 --> TRACK_A
    B4 --> TRACK_B
```

---

## 4. 기능적 요구사항 (Functional Requirements)

### [Core] 공통 비전 전처리 및 레이아웃 분석
| ID | 요구사항 명 | 세부 설명 | 우선순위 |
| :--- | :--- | :--- | :---: |
| **FR-CORE-01** | 기하학적 왜곡 보정 (Dewarping & Deskewing) | OpenCV 윤곽선(Contour) 검출 기반 4꼭짓점 추적 및 원근 변환(Perspective Transform)으로 기울어지거나 비틀린 문서를 정면 2D 평면화 | **P0 (Must)** |
| **FR-CORE-02** | 이미지 품질 전처리 | Adaptive Thresholding, Gaussian Blur, CLAHE(대비 제한 적응 히스토그램 평활화)를 적용하여 영수증 구김 및 그림자 노이즈 제거 | **P0 (Must)** |
| **FR-CORE-03** | 문서 레이아웃 분석 (DLA) | 다단 본문, 표(Table), 차트(Figure), 캡션, 헤더/푸터 영역 자동 분할 및 바운딩 박스 라벨링 | **P0 (Must)** |
| **FR-CORE-04** | 하이브리드 파싱 연계 | 텍스트/숫자는 PaddleOCR/Surya로 고속 정밀 추출, 차트/도표는 로컬 경량 VLM(Qwen2-VL)으로 멀티모달 요약문 생성 | **P1 (Should)** |
| **FR-CORE-05** | 엄격한 JSON 스키마 강제화 | Pydantic 및 Instructor를 사용하여 추출 필드 누락 방지 및 타입 안전성 보장 | **P0 (Must)** |

### [Track A] 비정형 증빙 회계 분개 파이프라인
| ID | 요구사항 명 | 세부 설명 | 우선순위 |
| :--- | :--- | :--- | :---: |
| **FR-ACC-01** | 주요 재무 메타데이터 추출 | 사업자등록번호, 거래일시(ISO8601), 상호명, 공급가액, 부가세, 합계금액, 품목 리스트 파싱 | **P0 (Must)** |
| **FR-ACC-02** | 사업자번호 유효성 검증 | 국세청 10자리 사업자등록번호 체크섬 공식 알고리즘 검증 로직 구현 | **P0 (Must)** |
| **FR-ACC-03** | 산술 무결성 검증 (Arithmetic Validation) | `공급가액 + 부가세 == 총 합계금액` 산술 검증 강제 (불일치 시 에러 플래그 설정) | **P0 (Must)** |
| **FR-ACC-04** | 계정과목 자동 매핑 | 공급자 업종 코드(표준산업분류) 및 품목 키워드 기반 표준 계정과목(복리후생비, 여비교통비, 소모품비 등) 분류 및 신뢰도 점수 산출 | **P0 (Must)** |
| **FR-ACC-05** | HITL 수동 검토 큐 (Review Queue) | 신뢰도 임계치(Threshold < 0.85) 미달, 산술 불일치, 체크섬 오류 건은 별도 관리자 큐로 격리 및 수정 UI 연계 | **P0 (Must)** |

### [Track B] RAG 복합 문서 구조화 엔진
| ID | 요구사항 명 | 세부 설명 | 우선순위 |
| :--- | :--- | :--- | :---: |
| **FR-RAG-01** | 다단 문서 읽기 순서(Reading Order) 복원 | 다단 컬럼 레이아웃을 좌->우, 상->하 흐름으로 올바르게 직렬화하여 텍스트 단절 방지 | **P0 (Must)** |
| **FR-RAG-02** | 복합 표 구조 복원 (TSR) | 복수 행/열 병합 셀(Rowspan/Colspan)을 완벽 보존하여 HTML `<table>` 또는 표준 Markdown 구조로 변환 | **P0 (Must)** |
| **FR-RAG-03** | 계층형 시맨틱 청킹 (Breadcrumb Chunking) | H1 > H2 > H3 위계 및 문서 제목, 페이지 번호 메타데이터를 청크 헤더에 주입하여 문맥 보존 | **P0 (Must)** |
| **FR-RAG-04** | 임베딩 & 서버리스 벡터 스토어 | 파싱된 청크 및 메타데이터를 LanceDB / Parquet에 저장하고 하이브리드(Dense+Sparse) 검색 지원 | **P1 (Should)** |
| **FR-RAG-05** | 정량적 RAG 벤치마크 평가 | Naive PyPDF 파서 vs 본 엔진 간 Retrieval Recall@5, Recall@10, NDCG@10 성능 비교 평가 파이프라인 구축 | **P0 (Must)** |

---

## 5. 비기능적 요구사항 (Non-Functional Requirements)

1. **정확도 및 무결성 (Accuracy & Integrity)**:
   - 회계 산술 불일치율: **0.0%** (불일치 건은 무조건 HITL 큐로 격리)
   - OCR 한글/숫자 인식 정확도(CER): **3% 이하** 달성
2. **성능 및 처리 속도 (Performance)**:
   - 단일 영수증 이미지 전처리 + OCR 처리 시간: **< 1.5초** (GPU 환경) / **< 3.5초** (CPU 환경)
   - 복합 10페이지 보고서 PDF 구조화 파싱 시간: **< 15초**
3. **확장성 및 인프라 효율성 (Scalability)**:
   - 무거운 외부 상용 API(GPT-4o 등) 의존도를 낮추고, 로컬 경량 모델(PaddleOCR, Qwen2-VL 2B~7B)을 활용하여 운영 비용 최소화
   - 배치 데이터 집계는 DuckDB로 가속하여 추가 인프라 부하 절감
4. **모듈성 및 결합도 (Modularity)**:
   - 전처리 코어 엔진과 다운스트림 트랙(회계 / RAG) 간 인터페이스는 Pydantic 스키마 기반 엄격한 Contract로 분리

---

## 6. 데이터 모델 및 스키마 명세 (Core Schema)

### 6.1 영수증/증빙 구조화 스키마 (`ReceiptDocument`)
```python
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class LineItem(BaseModel):
    name: str = Field(description="품목명")
    quantity: Optional[int] = Field(default=1, description="수량")
    unit_price: Optional[int] = Field(default=None, description="단가")
    total_amount: int = Field(description="품목별 총액")

class ReceiptDocument(BaseModel):
    business_number: str = Field(description="10자리 사업자등록번호 (xxx-xx-xxxxx)")
    business_name: str = Field(description="상호명/가맹점명")
    business_category: Optional[str] = Field(default=None, description="업종/업태")
    transaction_date: datetime = Field(description="결제 일시")
    supply_amount: int = Field(description="공급가액")
    tax_amount: int = Field(description="부가세(VAT)")
    total_amount: int = Field(description="합계 금액")
    items: List[LineItem] = Field(default_factory=list, description="구매 품목 리스트")
    account_subject: str = Field(description="추천 계정과목 (복리후생비, 여비교통비 등)")
    confidence_score: float = Field(ge=0.0, le=1.0, description="인식 및 분류 신뢰도")
    is_arithmetic_valid: bool = Field(description="공급가+부가세==합계 일치 여부")
    requires_review: bool = Field(description="HITL 검토 필요 여부")
```

### 6.2 복합 문서 청크 스키마 (`StructuredDocChunk`)
```python
class StructuredDocChunk(BaseModel):
    chunk_id: str
    doc_id: str
    page_number: int
    breadcrumb: List[str] = Field(description="상위 계층 경로, 예: ['2. 재무 현황', '2.1 손익계산서']")
    content_type: str = Field(description="text | table | chart_summary")
    raw_content: str = Field(description="마크다운 텍스트 또는 HTML Table")
    visual_description: Optional[str] = Field(default=None, description="VLM이 요약한 차트 설명")
    vector_embedding: Optional[List[float]] = None
```

---

## 7. 정량적 성공 지표 (KPIs & Portfolio Metrics)

| 지표명 | 목표 수치 | 검증 방법 |
| :--- | :--- | :--- |
| **산술 오류 방어율** | **100% (오류 0건 유입)** | 산술 검증 로직 미통과 건의 100% HITL 큐 라우팅 실측 |
| **계정과목 추천 정확도 (Top-1)** | **90% 이상** | 라벨링된 테스트 영수증 데이터셋(100건) 기반 분류 정확도 측정 |
| **RAG Retrieval Recall@10** | **기존 Naive 대비 +25% 이상 향상** | 복합 보고서 질문-정답(QA) 벤치마크 데이터셋 구축 및 검색 평가 |
| **표(Table) 데이터 검색 NDCG@5** | **0.82 이상 달성** | 복잡 병합 표 수치 질의에 대한 검색 랭킹 평가 |

---

## 8. 마일스톤 및 개발 로드맵

- **Phase 1: 기반 인프라 & 공통 전처리 코어 구축 (Week 1)**
  - OpenCV Dewarping & Deskewing 알고리즘 파이프라인 구현
  - PaddleOCR / Surya 통합 테스트 및 텍스트/영역 바운딩 박스 추출
- **Phase 2: [Track A] 회계 증빙 분개 엔진 구현 (Week 2)**
  - Pydantic 스키마 정의 및 사업자번호/산술 검증 엔진 개발
  - 가맹점 업종 기반 계정과목 매핑 로직 및 HITL 큐(Redis/PostgreSQL) 연동
- **Phase 3: [Track B] RAG 복합 문서 구조화 & VLM 파이프라인 (Week 3)**
  - Docling/Marker 기반 다단 및 병합 표(TSR) 복원
  - Qwen2-VL 로컬 서빙 및 차트/도표 캡셔닝 모듈 결합
  - 계층형 Breadcrumb 시맨틱 청킹 & LanceDB 저장
- **Phase 4: 정량 벤치마크 구축 & 포트폴리오 패키징 (Week 4)**
  - Naive PyPDF vs 본 파이프라인 비교 벤치마크 리포트 자동 생성
  - 데모 UI(Fastify/FastAPI + React/Streamlit) 및 GitHub 쇼케이스 문서화
