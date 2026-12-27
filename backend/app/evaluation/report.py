"""Machine-readable evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

from app.config import Settings, get_settings
from app.evaluation.store import get_run, list_run_items, list_run_metrics


def build_report(
    run_id: UUID,
    *,
    settings: Settings | None = None,
    connection=None,
) -> dict[str, Any]:
    run = get_run(run_id, connection=connection)
    items = list_run_items(run_id, connection=connection)
    metrics = list_run_metrics(run_id, connection=connection)
    held_out = bool(run["held_out"])
    return {
        "run_id": str(run["id"]),
        "split": run["split"],
        "held_out": held_out,
        "label": "HELD-OUT TEST" if held_out else "DEVELOPMENT",
        "status": run["status"],
        "snapshot": run["snapshot"],
        "summary": run["summary"],
        "items": items,
        "metrics": metrics,
    }


def export_report(
    run_id: UUID,
    *,
    fmt: str = "json",
    settings: Settings | None = None,
    connection=None,
) -> Path:
    resolved = settings if settings is not None else get_settings()
    report = build_report(run_id, settings=resolved, connection=connection)
    resolved.eval_runs_dir.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        path = resolved.eval_runs_dir / f"{run_id}.jsonl"
        run_payload = {
            key: report[key] for key in report if key not in {"items", "metrics"}
        }
        lines = [json.dumps({"type": "run", **run_payload}, default=str)]
        for item in report["items"]:
            lines.append(json.dumps({"type": "item", **item}, default=str))
        for metric in report["metrics"]:
            lines.append(json.dumps({"type": "metric", **metric}, default=str))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    path = resolved.eval_runs_dir / f"{run_id}.json"
    path.write_text(json.dumps(report, default=str, indent=2) + "\n", encoding="utf-8")
    return path


def compare_runs(
    run_ids: list[UUID],
    *,
    connection=None,
) -> dict[str, Any]:
    reports = [build_report(run_id, connection=connection) for run_id in run_ids]
    return {
        "label": (
            "HELD-OUT TEST"
            if any(report["held_out"] for report in reports)
            else "DEVELOPMENT"
        ),
        "runs": [
            {
                "run_id": report["run_id"],
                "split": report["split"],
                "held_out": report["held_out"],
                "label": report["label"],
                "summary": report["summary"],
            }
            for report in reports
        ],
    }
