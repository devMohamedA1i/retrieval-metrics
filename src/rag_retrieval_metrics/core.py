"""Recall/Precision/MRR/MAP/NDCG retrieval metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    query_id: str
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    average_precision: float
    ndcg_at_k: float

    def to_dict(self):
        return {
            "query_id": self.query_id,
            "recall_at_k": round(self.recall_at_k, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "mrr": round(self.reciprocal_rank, 4),
            "average_precision": round(self.average_precision, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
        }


def _relevant_set(relevant):
    if isinstance(relevant, dict):
        return {str(k) for k, grade in relevant.items() if float(grade) > 0}
    return {str(x) for x in relevant}


def _dcg(grades):
    return sum(
        (2 ** float(grade) - 1) / math.log2(index + 2)
        for index, grade in enumerate(grades)
        if float(grade) > 0
    )


def evaluate_query(query_id, retrieved, relevant, k=10):
    retrieved = [str(x) for x in retrieved]
    relevant_set = _relevant_set(relevant)
    grades = {}
    if isinstance(relevant, dict):
        grades = {str(k): float(v) for k, v in relevant.items()}
    else:
        grades = {str(x): 1.0 for x in relevant}
    top_k = retrieved[: int(k)]
    hits = [doc in relevant_set for doc in top_k]
    recall = sum(hits) / len(relevant_set) if relevant_set else 0.0
    precision = sum(hits) / len(top_k) if top_k else 0.0
    rr = 0.0
    for index, hit in enumerate(hits, 1):
        if hit:
            rr = 1.0 / index
            break
    precisions = []
    running_hits = 0
    for index, hit in enumerate(hits, 1):
        if hit:
            running_hits += 1
            precisions.append(running_hits / index)
    ap = sum(precisions) / len(relevant_set) if relevant_set and precisions else 0.0
    ideal = sorted(grades.values(), reverse=True)[: int(k)]
    dcg = _dcg([grades.get(doc, 0.0) for doc in top_k])
    idcg = _dcg(ideal)
    ndcg = dcg / idcg if idcg else 0.0
    return QueryMetrics(str(query_id), recall, precision, rr, ap, ndcg)


def evaluate(run, relevance, k=10):
    per_query = []
    for query_id, retrieved in run.items():
        relevant = relevance.get(query_id, [])
        per_query.append(evaluate_query(query_id, retrieved, relevant, k=k))
    if not per_query:
        return {"queries": 0, "per_query": []}

    def mean(attr):
        return round(sum(getattr(q, attr) for q in per_query) / len(per_query), 4)

    return {
        "queries": len(per_query),
        "recall_at_k": mean("recall_at_k"),
        "precision_at_k": mean("precision_at_k"),
        "mrr": mean("reciprocal_rank"),
        "map": mean("average_precision"),
        "ndcg_at_k": mean("ndcg_at_k"),
        "per_query": [q.to_dict() for q in per_query],
    }
