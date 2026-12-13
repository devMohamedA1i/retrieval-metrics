import json

from rag_retrieval_metrics import evaluate, evaluate_query
from rag_retrieval_metrics.cli import main


def test_metrics():
    q = evaluate_query("q1", ["a", "x", "b"], {"a": 2, "b": 1, "c": 1}, k=3)
    assert q.recall_at_k == 2 / 3
    assert q.precision_at_k == 2 / 3
    assert q.reciprocal_rank == 1.0
    assert q.ndcg_at_k > 0.8


def test_aggregate_and_cli(tmp_path, capsys):
    run = {"q1": ["a", "b"], "q2": ["x"]}
    rel = {"q1": ["a"], "q2": ["y"]}
    report = evaluate(run, rel, k=2)
    assert report["mrr"] == 0.5
    run_path = tmp_path / "run.json"
    rel_path = tmp_path / "rel.json"
    run_path.write_text(json.dumps(run))
    rel_path.write_text(json.dumps(rel))
    assert main(["--run", str(run_path), "--relevance", str(rel_path), "--k", "2", "--json"]) == 0
    assert '"mrr": 0.5' in capsys.readouterr().out
