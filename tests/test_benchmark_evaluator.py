"""
Unit tests for RAG Benchmark Evaluator (Recall@K and NDCG@K).
"""

from src.benchmark.evaluator import (
    compute_recall_at_k,
    compute_ndcg_at_k,
    BenchmarkEvaluator
)


def test_compute_recall_and_ndcg():
    retrieved = ["doc_A", "doc_B", "doc_C", "doc_D", "doc_E"]
    ground_truth = ["doc_A", "doc_C"]
    relevance_map = {"doc_A": 3.0, "doc_C": 2.0}

    # Recall@3: doc_A, doc_B, doc_C -> both hits -> 2/2 = 1.0
    recall_3 = compute_recall_at_k(retrieved, ground_truth, k=3)
    assert recall_3 == 1.0

    # Recall@1: doc_A only -> 1/2 = 0.5
    recall_1 = compute_recall_at_k(retrieved, ground_truth, k=1)
    assert recall_1 == 0.5

    # NDCG@3
    ndcg_3 = compute_ndcg_at_k(retrieved, relevance_map, k=3)
    assert 0.8 <= ndcg_3 <= 1.0


def test_comparative_benchmark_workflow():
    dataset = [
        {
            "query": "영업1팀 매출",
            "ground_truth_ids": ["chunk_struct_sales"],
            "relevance_map": {"chunk_struct_sales": 3.0}
        },
        {
            "query": "임차료 및 비용 내역",
            "ground_truth_ids": ["chunk_struct_rent"],
            "relevance_map": {"chunk_struct_rent": 3.0}
        }
    ]

    evaluator = BenchmarkEvaluator(dataset)

    # Simulated naive search: returns generic/noisy chunks
    def naive_search(q, k):
        return ["chunk_noise_1", "chunk_noise_2", "chunk_struct_sales"]

    # Simulated structured search: returns accurate chunk at rank 1
    def structured_search(q, k):
        if "매출" in q:
            return ["chunk_struct_sales", "chunk_noise_1"]
        return ["chunk_struct_rent", "chunk_noise_2"]

    report = evaluator.run_comparative_benchmark(naive_search, structured_search, k=1)

    assert "naive_pipeline" in report
    assert "structured_pipeline" in report
    assert "improvement" in report
    # Structured pipeline at k=1 should have recall@1 = 1.0 while naive has 0.0
    assert report["structured_pipeline"]["recall@1"] > report["naive_pipeline"]["recall@1"]
