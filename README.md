# DocuEngine AI: 엔터프라이즈 멀티모달 문서 지능(IDP) & RAG·회계 자동화 파이프라인

기업 내 발생하는 **비정형 재무 증빙(영수증·세금계산서)**과 **복합 기술·사업 보고서(다단·표·차트 PDF)**를 단일 공통 코어 엔진으로 전처리·구조화하고, 이를 **[회계 무결성 분개]**와 **[고정밀 RAG 지식 검색]**으로 연결하는 End-to-End 지능형 문서 처리 파이프라인입니다.

---

## 🎯 핵심 특징 (Key Highlights)

- **공통 비전 전처리 코어 (OpenCV)**: 기울어짐(Deskewing) 및 원근 왜곡(Dewarping) 자동 보정, 적응형 이진화
- **Track A: 회계 무결성 분개**:
  - 국세청 10자리 사업자등록번호 유효성 체크섬 검증
  - `공급가액 + 세액 == 합계금액` 산술 검증 강제 (산술 오차 0% 보장)
  - 업종/품목 기반 비용 계정과목(복리후생비, 여비교통비 등) 자동 추천
  - 신뢰도 미달(<0.85) 및 산술 불일치 시 **HITL(Human-in-the-Loop) 수동 검토 큐** 라우팅
- **Track B: RAG 복합 문서 구조화**:
  - 다단 텍스트 Reading Order 직렬화 복원
  - 복합 병합 표(Merged Cells) HTML `<table>` / Markdown 구조 보존 (TSR)
  - 로컬 경량 VLM(Qwen2-VL) 기반 차트/도표 캡셔닝
  - 계층형 Breadcrumb 메타데이터 주입 시맨틱 청킹 & LanceDB 저장
  - Naive PyPDF 파서 대비 Retrieval Recall 및 NDCG 정량 벤치마크 지표 증명

---

## 📁 디렉토리 구조

```
ocr-demo/
├── docs/
│   ├── PRD.md                 # 제품 요구사항 정의서
│   └── project_spec.md        # 프로젝트 통합 상세 기획서
├── src/
│   ├── core/                  # 공통 전처리 & 레이아웃 DLA 코어
│   │   ├── geometry.py        # OpenCV Dewarping & Deskewing
│   │   ├── layout.py          # 영역 분할 및 Reading Order 복원
│   │   └── ocr_engine.py      # OCR 하이브리드 파싱 래퍼
│   ├── accounting/            # Track A: 회계 분개 & 검증 파이프라인
│   │   ├── schema.py          # Pydantic 영수증 스키마
│   │   ├── validator.py       # 사업자번호 및 산술 검증
│   │   ├── classifier.py      # 계정과목 추천 엔진
│   │   └── hitl_queue.py      # 수동 검토 큐
│   ├── rag_engine/            # Track B: 복합 문서 구조화 & 청킹
│   │   ├── table_recovery.py  # 복합 표 TSR 복원
│   │   ├── vlm_captioner.py   # 차트/도표 VLM 요약
│   │   ├── chunker.py         # Breadcrumb 시맨틱 청커
│   │   └── vector_store.py    # LanceDB 연동
│   ├── benchmark/             # 정량 평가 (Recall@K, NDCG@K)
│   │   └── evaluator.py
│   └── main.py
├── tests/
└── requirements.txt
```

---

## ✈️ Plane 프로젝트 연동
- **프로젝트**: `OCR_MASTER` (`74365d67-c542-41e1-98d4-2c3469010401`)
- **모듈 (Modules)**:
  - `M1: Core IDP Engine`
  - `M2: Track A - 회계 분개 & HITL`
  - `M3: Track B - RAG 구조화 & VLM`
  - `M4: 벤치마크 평가 & 쇼케이스`
- **이슈 (Issues)**: 12개 구현 티켓 생성 및 모듈별 할당 완료
