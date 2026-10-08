"""
Unit tests for Hierarchical Semantic Chunker and LanceDB Vector Store.
"""

import shutil
import tempfile
from src.rag_engine.chunker import HierarchicalSemanticChunker
from src.rag_engine.vector_store import LanceVectorStore, simple_embedding_function


def test_markdown_chunking_with_breadcrumbs():
    doc = """# 1. 회사 개요
우리 회사는 글로벌 AI 테크 기업입니다.

## 1.1 재무 실적
2025년 총 매출은 500억 원을 기록하였습니다.

| 분기 | 매출(억) |
| --- | --- |
| Q1 | 120 |
| Q2 | 130 |
"""
    chunker = HierarchicalSemanticChunker()
    chunks = chunker.chunk_markdown(doc, doc_id="annual_report_2025")

    assert len(chunks) == 3
    # Check breadcrumb injection
    assert chunks[0].breadcrumb == ["1. 회사 개요"]
    assert "[1. 회사 개요]" in chunks[0].enriched_text

    assert chunks[1].breadcrumb == ["1. 회사 개요", "1.1 재무 실적"]
    assert "[1. 회사 개요 > 1.1 재무 실적]" in chunks[1].enriched_text

    assert chunks[2].content_type == "table"
    assert chunks[2].breadcrumb == ["1. 회사 개요", "1.1 재무 실적"]


def test_lancedb_vector_store_workflow():
    temp_dir = tempfile.mkdtemp()
    try:
        vstore = LanceVectorStore(db_uri=temp_dir, table_name="test_chunks")

        doc = """# 인공지능 연구 보고서
최신 대규모 언어 모델에 관한 기술 문서입니다.

## 성능 평가
NDCG 지표와 Recall 지표가 큰 폭으로 개선되었습니다.
"""
        chunker = HierarchicalSemanticChunker()
        chunks = chunker.chunk_markdown(doc)

        vstore.add_chunks(chunks)
        assert vstore.count() == 2

        # Search
        results = vstore.search("NDCG 지표와 Recall 성능", top_k=1)
        assert len(results) > 0
        assert "성능 평가" in results[0]["breadcrumb"]
    finally:
        shutil.rmtree(temp_dir)
