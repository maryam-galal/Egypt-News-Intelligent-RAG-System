"""Scheduled, keyword-driven YouTube collection for the Egypt News RAG.

This DAG is intentionally independent from the chatbot request path. It loads
persisted keywords (predefined plus entities extracted from newly collected
newspaper articles), searches YouTube in bounded date windows, registers
candidates, reuses already indexed transcripts, acquires captions/audio when
needed, validates chunks and embeddings, and updates checkpoints and run stats.

The DAG is safe to retry: a run keeps its keyword batch, candidates are unique
by video_id, transcript persistence is upsert-based, and completed keywords are
skipped on the next attempt.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict

import pendulum
from airflow.decorators import dag, task
from airflow.models.param import Param

PROJECT_ROOT = Path("/opt/airflow/project")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("EGYPT_NEWS_BASE_DIR", str(PROJECT_ROOT))

from src.youtube_auto_collection import (
    acquire_collection_candidates,
    discover_collection_candidates,
    finalize_collection_run,
    prepare_collection_run,
    validate_collection_run,
)
from src.youtube_auto_config import AutoCollectionConfig

CAIRO_TZ = pendulum.timezone("Africa/Cairo")
DEFAULT_SCHEDULE = "0 */6 * * *"

default_args = {
    "owner": "egypt-news-platform",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def _task_config(context: Dict[str, Any]) -> AutoCollectionConfig:
    """Apply optional Airflow trigger parameters on top of environment config."""
    config = AutoCollectionConfig.from_env()
    params = context.get("params") or {}
    overrides: dict[str, Any] = {}
    mode = str(params.get("mode") or "").strip().lower()
    if mode in {"incremental", "historical"}:
        overrides["mode"] = mode
    for param_name, field_name, minimum, maximum in (
        ("max_keywords", "max_keywords_per_run", 1, 50),
        ("max_api_requests", "max_api_requests_per_run", 1, 200),
        ("max_candidates", "max_candidates", 1, 200),
        ("max_acquisitions", "max_acquisitions", 0, 20),
        ("historical_days", "historical_days", 1, 90),
    ):
        raw = params.get(param_name)
        if raw is None or raw == "":
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        overrides[field_name] = max(minimum, min(maximum, value))
    if params.get("allow_cohere") is not None:
        overrides["allow_cohere"] = bool(params.get("allow_cohere"))
    if params.get("allow_local_whisper") is not None:
        overrides["allow_local_whisper"] = bool(params.get("allow_local_whisper"))
    if params.get("keep_audio") is not None:
        overrides["keep_audio"] = bool(params.get("keep_audio"))
    if params.get("channel_feeds_enabled") is not None:
        overrides["channel_feeds_enabled"] = bool(params.get("channel_feeds_enabled"))
    if params.get("channel_feeds_limit") is not None:
        try:
            overrides["channel_feeds_limit_per_tab"] = max(1, min(25, int(params["channel_feeds_limit"])))
        except (TypeError, ValueError):
            pass
    if params.get("run_gold_enrichment") is not None:
        overrides["gold_enrichment_enabled"] = bool(params.get("run_gold_enrichment"))
    return replace(config, **overrides) if overrides else config


def _run_id(context: Dict[str, Any]) -> str:
    return str(context.get("run_id") or "manual_youtube_collection")


def _dag_run_id(context: Dict[str, Any]) -> str | None:
    dag_run = context.get("dag_run")
    return getattr(dag_run, "run_id", None)


@dag(
    dag_id="egypt_news_youtube_auto_collection",
    description=(
        "Keyword-driven YouTube discovery, transcript acquisition, chunking, "
        "embedding and RAG indexing. Independent from chatbot questions."
    ),
    schedule=os.environ.get("YOUTUBE_AUTO_SCHEDULE", DEFAULT_SCHEDULE).strip()
    or DEFAULT_SCHEDULE,
    start_date=pendulum.datetime(2026, 1, 1, tz=CAIRO_TZ),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["egypt-news", "youtube", "rag", "automatic-collection"],
    params={
        "mode": Param(
            default="incremental",
            type="string",
            enum=["incremental", "historical"],
            title="Collection window mode",
            description="incremental uses checkpoints; historical uses the configured lookback.",
        ),
        "max_keywords": Param(default=8, type="integer", minimum=1, maximum=50),
        "max_api_requests": Param(default=20, type="integer", minimum=1, maximum=200),
        "max_candidates": Param(default=40, type="integer", minimum=1, maximum=200),
        "max_acquisitions": Param(default=3, type="integer", minimum=0, maximum=20),
        "historical_days": Param(default=7, type="integer", minimum=1, maximum=90),
        "allow_cohere": Param(default=False, type="boolean"),
        "allow_local_whisper": Param(default=False, type="boolean"),
        "keep_audio": Param(default=False, type="boolean"),
        "channel_feeds_enabled": Param(
            default=True,
            type="boolean",
            title="Zero-quota channel /shorts and /videos polling",
        ),
        "channel_feeds_limit": Param(default=5, type="integer", minimum=1, maximum=25),
        "run_gold_enrichment": Param(
            default=True,
            type="boolean",
            title="Run transcript-only Gold LLM analysis for map/entities/issues",
        ),
    },
)
def egypt_news_youtube_auto_collection_dag():
    @task(task_id="prepare_keywords_and_windows", execution_timeout=timedelta(minutes=20))
    def prepare_keywords_and_windows(**context) -> Dict[str, Any]:
        config = _task_config(context)
        return prepare_collection_run(
            run_id=_run_id(context),
            dag_run_id=_dag_run_id(context),
            mode=config.mode,
            config=config,
        )

    @task(task_id="discover_youtube_candidates", execution_timeout=timedelta(minutes=30))
    def discover_youtube_candidates(prepared: Dict[str, Any], **context) -> Dict[str, Any]:
        config = _task_config(context)
        return discover_collection_candidates(prepared, config=config)

    @task(task_id="acquire_transcripts_and_index", execution_timeout=timedelta(hours=2))
    def acquire_transcripts_and_index(discovered: Dict[str, Any], **context) -> Dict[str, Any]:
        config = _task_config(context)
        return acquire_collection_candidates(discovered, config=config)

    @task(task_id="validate_chunks_and_embeddings", execution_timeout=timedelta(minutes=45))
    def validate_chunks_and_embeddings(acquired: Dict[str, Any], **context) -> Dict[str, Any]:
        config = _task_config(context)
        return validate_collection_run(acquired, config=config)

    @task(task_id="enrich_youtube_gold_layer", execution_timeout=timedelta(minutes=30))
    def enrich_youtube_gold_layer(validated: Dict[str, Any], **context) -> Dict[str, Any]:
        config = _task_config(context)
        if not config.gold_enrichment_enabled:
            return {**dict(validated), "gold_enrichment": {"skipped": True}}
        from src.youtube_gold_enrichment import enrich_indexed_youtube_videos_to_gold

        try:
            enrichment = enrich_indexed_youtube_videos_to_gold(
                max_videos=max(3, min(15, config.max_acquisitions * 2 or 6))
            )
        except Exception as exc:
            enrichment = {"error": f"{type(exc).__name__}: {exc}"}
        return {**dict(validated), "gold_enrichment": enrichment}

    @task(task_id="finalize_run_stats", execution_timeout=timedelta(minutes=10))
    def finalize_run_stats(validated: Dict[str, Any], **context) -> Dict[str, Any]:
        config = _task_config(context)
        result = finalize_collection_run(validated, config=config)
        print("YouTube automatic collection finished:")
        print(
            {
                "run_id": result.get("run_id"),
                "status": result.get("status"),
                "stats": result.get("stats"),
                "candidate_counts": result.get("candidate_counts"),
                "keyword_counts": result.get("keyword_counts"),
                "gold_enrichment": validated.get("gold_enrichment"),
            }
        )
        return result

    prepared = prepare_keywords_and_windows()
    discovered = discover_youtube_candidates(prepared)
    acquired = acquire_transcripts_and_index(discovered)
    validated = validate_chunks_and_embeddings(acquired)
    enriched = enrich_youtube_gold_layer(validated)
    finalize_run_stats(enriched)


egypt_news_youtube_auto_collection_dag()
