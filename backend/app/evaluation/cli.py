"""CLI for the M5 evaluation framework."""

from __future__ import annotations

import argparse
import json
import sys
from uuid import UUID

from app.evaluation.corpus import ingest_corpus
from app.evaluation.dataset import validate_dataset
from app.evaluation.errors import EvaluationError
from app.evaluation.report import compare_runs, export_report
from app.evaluation.runner import run_evaluation, tune_check
from app.evaluation.store import get_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate-dataset")
    sub.add_parser("ingest-corpus")

    run_parser = sub.add_parser("run")
    run_parser.add_argument("--split", choices=("dev", "test"), default="dev")
    run_parser.add_argument("--confirm-held-out", action="store_true")
    run_parser.add_argument("--variants", default="A,B,C,D,E")
    run_parser.add_argument("--judge-repeats", type=int, default=1)

    report_parser = sub.add_parser("report")
    report_parser.add_argument("--run-id", required=True)
    report_parser.add_argument("--format", choices=("json", "jsonl"), default="json")

    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("--run-ids", required=True)

    tune_parser = sub.add_parser("tune-check")
    tune_parser.add_argument("--split", choices=("dev", "test"), default="dev")
    tune_parser.add_argument("--run-id")
    tune_parser.add_argument("--metrics-source", choices=("dev", "test"))

    args = parser.parse_args(argv)
    try:
        if args.command == "validate-dataset":
            print(json.dumps(validate_dataset(), indent=2))
            return 0
        if args.command == "ingest-corpus":
            print(json.dumps(ingest_corpus(), indent=2, default=str))
            return 0
        if args.command == "run":
            variants = [
                item.strip() for item in args.variants.split(",") if item.strip()
            ]
            if args.judge_repeats < 1:
                raise EvaluationError("judge_repeats must be a positive integer")
            summary = run_evaluation(
                split=args.split,
                confirm_held_out=args.confirm_held_out,
                variants=variants,
                judge_repeats=args.judge_repeats,
            )
            print(json.dumps(summary, indent=2, default=str))
            return 0
        if args.command == "report":
            path = export_report(UUID(args.run_id), fmt=args.format)
            print(str(path))
            return 0
        if args.command == "compare":
            run_ids = [
                UUID(item.strip()) for item in args.run_ids.split(",") if item.strip()
            ]
            print(json.dumps(compare_runs(run_ids), indent=2, default=str))
            return 0
        if args.command == "tune-check":
            held_out = None
            if args.run_id:
                held_out = bool(get_run(UUID(args.run_id))["held_out"])
            tune_check(
                split=args.split,
                run_held_out=held_out,
                metrics_source=args.metrics_source,
            )
            print("tune-check passed: development results only")
            return 0
    except EvaluationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ValueError:
        print("Evaluation command failed: invalid input", file=sys.stderr)
        return 1
    except Exception:
        print("Evaluation command failed (unexpected_error)", file=sys.stderr)
        return 1
    return 1
