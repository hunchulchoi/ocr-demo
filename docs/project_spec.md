# [통합 공고] 엔터프라이즈 멀티모달 문서 지능(IDP) & RAG·회계 자동화 파이프라인

## 1. 프로젝트 개요 (Overview)
본 프로젝트는 기업에서 발생하는 다양한 형태의 복합 비정형 문서(영수증·세금계산서 등 **재무 증빙 문서**와 다단·표·차트가 포함된 **보고서·기술 PDF**)를 단일 파이프라인으로 전처리·구조화하고, 이를 **[회계 분개 자동화]**와 **[고정밀 RAG 지식 검색]**으로 연결하는 **엔터프라이즈 멀티모달 문서 처리(IDP) 통합 엔진** 구축 프로젝트입니다.

---

## 2. 해결하고자 하는 문제 (Problem Statement)
1. **문서 입력의 물리적 왜곡**: 촬영/스캔 시 구겨짐, 기울어짐, 그림자 등으로 인한 심각한 OCR 인식률 저하
2. **비정형 증빙의 수작업 분개 비용**: 영수증·계산서의 비정형 서식을 일일이 확인하고 계정과목을 수기 입력하는 비효율 및 입력 오차
3. **RAG 파이프라인의 정보 유실 병목**:
   - 기존 PyPDF/Naive 텍스트 추출 시 다단(Multi-column) 문서의 읽기 순서(Reading Order) 왜곡
   - 복합 병합 표(Merged Cells) 및 차트/도표 시각 데이터 파싱 실패로 인한 검색 정확도 급감
4. **산술 검증 및 예외 처리 부재**: AI의 파싱 환각(Hallucination)에 대한 비즈니스 무결성 검증 부재

---

## 3. 시스템 아키텍처 및 공통 코어 (Universal IDP Core)

```
[입력 문서: 영수증/계산서/보고서 PDF/이미지]
                    │
                    ▼
   [Core 1: 기하학적 전처리 & 왜곡 보정 (OpenCV)]
   - Contour 외곽선 검출, Perspective Transform (Dewarping, Deskewing)
   - Adaptive Thresholding, CLAHE 명암비 개선
                    │
                    ▼
   [Core 2: 문서 레이아웃 분석 (DLA) & 영역 분할]
   - 본문 / 다단 / 표(Table) / 차트(Figure) / 메타데이터 블록 분류
                    │
                    ▼
   [Core 3: 하이브리드 멀티모달 파싱 엔진]
   ├── 정밀 텍스트/숫자 OCR: PaddleOCR / Surya
   └── 시각 차트/도표 심층 해석: 로컬 경량 VLM (Qwen2-VL / InternVL)
                    │
                    ▼
   [Core 4: Pydantic / Instructor 스키마 강제화]
                    │
     ┌──────────────┴──────────────┐
     ▼                             ▼
[Track A: 회계 증빙 분개 파이프라인]   [Track B: 고정밀 RAG 구조화 엔진]
- 사업자번호 체크섬 검증           - HTML/Markdown 표 구조 복원
- 공급가액 + 부가세 = 합계 산술검증 - Breadcrumb 메타데이터 시맨틱 청킹
- 업종/품목 기반 계정과목 자동 매핑   - LanceDB 벡터 저장 및 검색 평가
- 신뢰도 미달 시 HITL 검토 큐 라우팅  - Retrieval Recall / NDCG 벤치마크
```

---

## 4. 모듈별 핵심 기능 명세 (Core Modules)

### 4.1 공통 전처리 & 레이아웃 분석 엔진 (Core)
- **OpenCV 기반 Dewarping & Deskewing**: 회전 및 원근 왜곡을 자동 감지하여 2D 평면 보정
- **Document Layout Analysis (DLA)**: Marker / Docling 구조 기반 다단 텍스트 및 레이아웃 분리, Reading Order 복원
- **로컬 경량 VLM 연계**: 문서 내 차트/다이어그램을 크롭하여 요약 텍스트 및 수치 메타데이터 생성

### 4.2 Track A: 비정형 증빙 회계 분개 파이프라인 (Finance Track)
- **핵심 메타데이터 추출**: 사업자등록번호(10자리 유효성 검증), 거래일시, 상호명, 품목 리스트
- **산술 무결성 검증**: `공급가액 + 부가세(VAT) == 총금액` 산술 검증 로직 강제
- **비용 계정과목 자동 추천**:
  - 가맹점 업종 코드 및 품목 키워드를 기반으로 비용 계정과목 매핑 (복리후생비, 여비교통비, 소모품비 등)
  - 추천 결과별 신뢰도(Confidence Score) 산출
- **Human-in-the-Loop (HITL) 큐**: 신뢰도 미달, 산술 불일치, 체크섬 오류 건은 관리자 수동 검토 큐로 격리

### 4.3 Track B: RAG 고정밀 복합 문서 구조화 엔진 (RAG Track)
- **고정밀 표 구조 복원 (TSR)**: 복잡한 행/열 병합 표를 HTML `<table>` 또는 정밀 Markdown으로 완벽 복원
- **문맥 보존 계층형 시맨틱 청킹**: H1 > H2 > H3 위계 구조와 섹션 경로(Breadcrumb)를 유지한 메타데이터 인젝션 청킹
- **임베딩 및 지식 저장**: LanceDB / Parquet 기반 벡터 및 정형 메타데이터 저장
- **정량적 벤치마크 평가**: 기존 Naive 텍스트 파서 대비 Retrieval Recall@K, NDCG@K 성능 개선 실측

---

## 5. 기술 스택 매트릭스 (Tech Stack)

| 구분 | 주요 기술 | 활용 목적 |
| :--- | :--- | :--- |
| **비전/전처리** | OpenCV, NumPy, Pillow | 기울기/원근 보정(Dewarp/Deskew), 노이즈 제거 |
| **OCR & 레이아웃** | PaddleOCR, Surya, Docling / Marker | 다국어/숫자 고정밀 인식, DLA, 표 구조 인식 |
| **멀티모달 AI** | Qwen2-VL / InternVL (Ollama / vLLM) | 로컬 차트/도표 캡셔닝 및 시각 정보 요약 |
| **구조화/검증** | Pydantic, Instructor | 엄격한 타입 안정성 및 JSON Schema 강제 |
| **백엔드/API** | Fastify (Node.js) or Spring Boot / Python FastAPI | 대용량 파일 비동기 처리 및 트랜잭션 관리 |
| **데이터/스토리지** | PostgreSQL, DuckDB, LanceDB, Parquet | 관계형 DB(원장), OLAP 분석 집계, 벡터 스토어 |
| **큐/비동기** | Redis / BullMQ (or Celery) | OCR 배치 작업 및 HITL 수동 검토 큐 운영 |

---

## 6. 포트폴리오 핵심 어필 포인트 (Portfolio Highlights)
1. **단순 Wrapper를 넘어서는 엔지니어링**:
   - 기하학적 전처리(OpenCV)부터 최신 DLA/표 복원, 경량 로컬 VLM 연계까지 End-to-End 파이프라인 구현
2. **도메인 무결성 보장 (회계 트랙)**:
   - 산술 수식 검증(`공급가+세액=합계`)과 Confidence Score 기반 HITL 예외 처리 큐 구축으로 프로덕션 레벨 신뢰성 입증
3. **정량적 성능 검증 (RAG 트랙)**:
   - Naive 파싱 대비 검색 품질(Recall/NDCG) 개선율을 정량 벤치마크 지표로 입증
4. **엔터프라이즈 확장성**:
   - 트랜잭션(PostgreSQL) + OLAP 분석(DuckDB) + 벡터 검색(LanceDB)의 모던 데이터 스택 조화
