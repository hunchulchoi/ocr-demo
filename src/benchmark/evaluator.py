"""
Quantitative RAG Evaluation Benchmark: Naive Parser vs Structured Engine.
Calculates Retrieval Recall@K and NDCG@K metrics to prove accuracy gain.
"""

from typing import List, Dict, Any, Tuple
import math
import numpy as np


def compute_dcg_at_k(relevance_scores: List[float], k: int) -> float:
    """
    Compute Discounted Cumulative Gain at rank K:
    DCG@K = sum((2^rel - 1) / log2(i + 1)) for i in 1..K
    """
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k], start=1):
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(i + 1)
    return dcg


def compute_ndcg_at_k(
    retrieved_ids: List[str],
    ground_truth_relevance: Dict[str, float],
    k: int = 5
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at rank K.
    """
    if not ground_truth_relevance:
        return 0.0

    # Actual DCG
    actual_scores = [ground_truth_relevance.get(doc_id, 0.0) for doc_id in retrieved_ids[:k]]
    actual_dcg = compute_dcg_at_k(actual_scores, k)

    # Ideal DCG (sorted descending)
    ideal_scores = sorted(list(ground_truth_relevance.values()), reverse=True)
    ideal_dcg = compute_dcg_at_k(ideal_scores, k)

    if ideal_dcg == 0.0:
        return 0.0

    return round(actual_dcg / ideal_dcg, 4)


def compute_recall_at_k(
    retrieved_ids: List[str],
    ground_truth_ids: List[str],
    k: int = 5
) -> float:
    """
    Compute Recall@K = |Retrieved_K intersect GroundTruth| / |GroundTruth|
    """
    if not ground_truth_ids:
        return 0.0

    top_k_set = set(retrieved_ids[:k])
    gt_set = set(ground_truth_ids)
    hits = len(top_k_set.intersection(gt_set))
    return round(hits / len(gt_set), 4)


class BenchmarkEvaluator:
    """
    Runs automated comparative benchmark between Naive and Structured RAG pipelines.
    """

    def __init__(self, queries_and_ground_truths: List[Dict[str, Any]]):
        """
        queries_and_ground_truths structure:
        [
            {
                "query": "2025년 상반기 영업1팀 매출액",
                "ground_truth_ids": ["chunk_table_sales"],
                "relevance_map": {"chunk_table_sales": 3.0, "chunk_overview": 1.0}
            },
            ...
        ]
        """
        self.dataset = queries_and_ground_truths

    def evaluate_retriever(
        self,
        search_fn,
        k: int = 5
    ) -> Dict[str, float]:
        """
        Evaluate a given search function over the benchmark dataset.
        search_fn: callable(query_str, top_k) -> List[chunk_id_str]
        """
        recalls = []
        ndcgs = []

        for item in self.dataset:
            query = item["query"]
            gt_ids = item["ground_truth_ids"]
            rel_map = item["relevance_map"]

            retrieved_chunks = search_fn(query, k)
            retrieved_ids = [c["chunk_id"] if isinstance(c, dict) else c for c in retrieved_chunks]

            r = compute_recall_at_k(retrieved_ids, gt_ids, k=k)
            n = compute_ndcg_at_k(retrieved_ids, rel_map, k=k)

            recalls.append(r)
            ndcgs.append(n)

        avg_recall = round(float(np.mean(recalls)), 4)
        avg_ndcg = round(float(np.mean(ndcgs)), 4)

        return {
            f"recall@{k}": avg_recall,
            f"ndcg@{k}": avg_ndcg
        }

    def run_comparative_benchmark(
        self,
        naive_search_fn,
        structured_search_fn,
        k: int = 5
    ) -> Dict[str, Any]:
        """
        Compare Naive pipeline vs Structured pipeline and report relative gains.
        """
        naive_metrics = self.evaluate_retriever(naive_search_fn, k=k)
        struct_metrics = self.evaluate_retriever(structured_search_fn, k=k)

        # Calculate percentage gains
        n_rec = naive_metrics[f"recall@{k}"]
        s_rec = struct_metrics[f"recall@{k}"]
        rec_gain = round(((s_rec - n_rec) / n_rec * 100), 2) if n_rec > 0 else 100.0

        n_ndcg = naive_metrics[f"ndcg@{k}"]
        s_ndcg = struct_metrics[f"ndcg@{k}"]
        ndcg_gain = round(((s_ndcg - n_ndcg) / n_ndcg * 100), 2) if n_ndcg > 0 else 100.0

        return {
            "naive_pipeline": naive_metrics,
            "structured_pipeline": struct_metrics,
            "improvement": {
                f"recall@{k}_gain_pct": f"+{rec_gain}%",
                f"ndcg@{k}_gain_pct": f"+{ndcg_gain}%"
            }
        }
