"""Usage recording and optional cost calculation for evaluation runs."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings

PURPOSE_BY_SCHEMA = {
    "QueryAnalysis": "analyze",
    "EvidenceGrade": "grade",
    "GeneratedAnswer": "generate",
    "VerificationResult": "verify",
    "RerankResult": "rerank",
    "CorrectnessJudgement": "correctness",
    "FaithfulnessJudgement": "faithfulness",
    "embedding": "embedding",
}


@dataclass
class UsageEvent:
    kind: str
    purpose: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    latency_ms: int | None
    cost_usd: float | None = None


@dataclass
class UsageRecorder:
    events: list[UsageEvent] = field(default_factory=list)

    def record(self, payload: dict[str, Any]) -> None:
        schema_name = str(payload.get("schema_name") or "")
        purpose = PURPOSE_BY_SCHEMA.get(schema_name, schema_name or "llm")
        self.events.append(
            UsageEvent(
                kind=str(payload.get("kind") or "llm"),
                purpose=purpose,
                model=str(payload.get("model") or ""),
                input_tokens=_as_optional_int(payload.get("input_tokens")),
                output_tokens=_as_optional_int(payload.get("output_tokens")),
                total_tokens=_as_optional_int(payload.get("total_tokens")),
                latency_ms=_as_optional_int(payload.get("latency_ms")),
            )
        )

    def callback(self) -> Callable[[dict[str, Any]], None]:
        return self.record

    def snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": event.kind,
                "purpose": event.purpose,
                "model": event.model,
                "input_tokens": event.input_tokens,
                "output_tokens": event.output_tokens,
                "total_tokens": event.total_tokens,
                "latency_ms": event.latency_ms,
                "cost_usd": event.cost_usd,
            }
            for event in self.events
        ]

    def extend_from_snapshot(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            event = UsageEvent(
                kind=str(row.get("kind") or "llm"),
                purpose=str(row.get("purpose") or "llm"),
                model=str(row.get("model") or ""),
                input_tokens=_as_optional_int(row.get("input_tokens")),
                output_tokens=_as_optional_int(row.get("output_tokens")),
                total_tokens=_as_optional_int(row.get("total_tokens")),
                latency_ms=_as_optional_int(row.get("latency_ms")),
                cost_usd=(
                    float(row["cost_usd"])
                    if isinstance(row.get("cost_usd"), int | float)
                    and not isinstance(row.get("cost_usd"), bool)
                    else None
                ),
            )
            self.events.append(event)


def apply_costs(events: list[UsageEvent], settings: Settings) -> None:
    for event in events:
        event.cost_usd = estimate_cost(event, settings)


def estimate_cost(event: UsageEvent, settings: Settings) -> float | None:
    input_price, output_price = _prices_for(event, settings)
    if event.purpose == "embedding":
        if event.input_tokens is None or input_price is None:
            return None
        return (event.input_tokens / 1_000_000) * input_price
    if (
        event.input_tokens is None
        or event.output_tokens is None
        or input_price is None
        or output_price is None
    ):
        return None
    return (event.input_tokens / 1_000_000) * input_price + (
        event.output_tokens / 1_000_000
    ) * output_price


def summarize_usage(events: list[UsageEvent]) -> dict[str, Any]:
    by_purpose: dict[str, dict[str, Any]] = {}
    for event in events:
        bucket = by_purpose.setdefault(
            event.purpose,
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_ms": 0,
                "cost_usd": 0.0,
                "missing_tokens": False,
                "missing_cost": False,
                "calls": 0,
            },
        )
        bucket["calls"] += 1
        if event.latency_ms is not None:
            bucket["latency_ms"] += event.latency_ms
        if event.input_tokens is None or (
            event.purpose != "embedding" and event.output_tokens is None
        ):
            bucket["missing_tokens"] = True
        else:
            bucket["input_tokens"] += event.input_tokens
            if event.output_tokens is not None:
                bucket["output_tokens"] += event.output_tokens
            if event.total_tokens is not None:
                bucket["total_tokens"] += event.total_tokens
            elif event.output_tokens is not None:
                bucket["total_tokens"] += event.input_tokens + event.output_tokens
            else:
                bucket["total_tokens"] += event.input_tokens
        if event.cost_usd is None:
            bucket["missing_cost"] = True
        else:
            bucket["cost_usd"] += event.cost_usd
    for bucket in by_purpose.values():
        if bucket["missing_tokens"]:
            bucket["input_tokens"] = None
            bucket["output_tokens"] = None
            bucket["total_tokens"] = None
        if bucket["missing_cost"]:
            bucket["cost_usd"] = None
        del bucket["missing_tokens"]
        del bucket["missing_cost"]
    total_cost = None
    if events and all(event.cost_usd is not None for event in events):
        total_cost = sum(event.cost_usd or 0.0 for event in events)
    return {"by_purpose": by_purpose, "total_cost_usd": total_cost}


def _prices_for(
    event: UsageEvent, settings: Settings
) -> tuple[float | None, float | None]:
    if event.purpose == "embedding" or event.model == settings.embedding_model:
        return settings.eval_price_embedding_input_per_million, None
    if event.model == settings.llm_fast_model or event.purpose == "analyze":
        return (
            settings.eval_price_fast_input_per_million,
            settings.eval_price_fast_output_per_million,
        )
    if event.model == settings.llm_answer_model or event.purpose == "generate":
        return (
            settings.eval_price_answer_input_per_million,
            settings.eval_price_answer_output_per_million,
        )
    return (
        settings.eval_price_judge_input_per_million,
        settings.eval_price_judge_output_per_million,
    )


def observe_llm(llm: Any, recorder: UsageRecorder) -> Any:
    """Attach usage capture to injected LLM clients without dropping events."""
    if hasattr(llm, "_usage_recorder"):
        if getattr(llm, "_usage_recorder", None) is None:
            llm._usage_recorder = recorder.callback()
        return llm
    return _ObservingLLM(llm, recorder)


def observe_embeddings(embeddings: Any, recorder: UsageRecorder) -> Any:
    if hasattr(embeddings, "_usage_recorder"):
        if getattr(embeddings, "_usage_recorder", None) is None:
            embeddings._usage_recorder = recorder.callback()
        return embeddings
    return _ObservingEmbeddings(embeddings, recorder)


class _ObservingLLM:
    def __init__(self, inner: Any, recorder: UsageRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def parse(self, **kwargs: Any) -> Any:
        started = time.perf_counter()
        result = self._inner.parse(**kwargs)
        schema = kwargs.get("schema")
        self._recorder.record(
            {
                "kind": "llm",
                "schema_name": getattr(schema, "__name__", "") or "",
                "model": str(kwargs.get("model") or ""),
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "latency_ms": int((time.perf_counter() - started) * 1000),
            }
        )
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ObservingEmbeddings:
    def __init__(self, inner: Any, recorder: UsageRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def embed_texts(self, texts: Any) -> Any:
        started = time.perf_counter()
        result = self._inner.embed_texts(texts)
        self._recorder.record(
            {
                "kind": "embedding",
                "schema_name": "embedding",
                "model": "",
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "latency_ms": int((time.perf_counter() - started) * 1000),
            }
        )
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _as_optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value
