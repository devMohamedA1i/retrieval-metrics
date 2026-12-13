# rag-retrieval-metrics

Computes Recall@K, Precision@K, MRR, MAP, and NDCG@K with per-query CLI diagnostics for retrieval runs.
A Python package for RAG pipelines and local search that runs locally, with a test suite designed to pass completely offline.

## Problem

Retrieval quality needs graded, comparable metrics rather than anecdotes. This package evaluates ranked lists against binary or graded relevance judgments.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Evaluate a run:

```bash
rag-retrieval-metrics --run run.json --relevance qrels.json --k 10 --json
```

3. Python API:

```python
from rag_retrieval_metrics import evaluate_query

print(evaluate_query("q1", ["a", "b"], {"a": 2, "b": 1}, k=2).to_dict())
```

## Architecture

Metrics use standard definitions: recall/precision at K, reciprocal rank of the first hit, average precision over relevant docs, and NDCG with exponential gains against the ideal ranking.

## Usage

CLI flags: `--run PATH`, `--relevance PATH`, `--k`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
