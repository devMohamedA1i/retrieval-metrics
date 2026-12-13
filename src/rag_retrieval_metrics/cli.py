"""CLI for rag-retrieval-metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import evaluate


def build_parser():
    p = argparse.ArgumentParser(
        prog="rag-retrieval-metrics",
        description="Compute retrieval metrics from run and relevance files.",
    )
    p.add_argument("--run", type=Path, required=True, help="JSON map query_id -> ranked doc ids")
    p.add_argument(
        "--relevance", type=Path, required=True, help="JSON map query_id -> relevant ids or grades"
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run = json.loads(args.run.read_text(encoding="utf-8"))
        relevance = json.loads(args.relevance.read_text(encoding="utf-8"))
        report = evaluate(run, relevance, k=args.k)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"queries={report['queries']} recall@{args.k}={report['recall_at_k']} "
                f"precision@{args.k}={report['precision_at_k']} "
                f"mrr={report['mrr']} map={report['map']} ndcg@{args.k}={report['ndcg_at_k']}"
            )
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
