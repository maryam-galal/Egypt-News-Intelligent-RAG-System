'''pipeline orchestrator, doesn't do the work itself'''
import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

from src.scraper import scrape_source
from src.storage import (
    get_existing_canonical_urls,
    load_sources_config,
    save_scraped_data,
)

logger = logging.getLogger("run_scraper")
CAIRO_TZ = ZoneInfo("Africa/Cairo")


def run_pipeline(
    custom_urls: list[str] | None = None,
    max_articles_per_source: int | None = None,
    fetch_full_text: bool = True,
    run_id: str | None = None,
    skip_scrape: bool = False,
    analyze: bool = False,
    analysis_limit: int = 30,
    build_insights: bool = False,
) -> dict:
    sources, settings = load_sources_config(override_urls=custom_urls)
    max_arts = (
        max_articles_per_source
        if max_articles_per_source is not None
        else int(settings.get("max_articles_per_source", 0))
    )
    delay_sec = float(settings.get("delay_between_articles_seconds", 0.2))
    timeout_sec = int(settings.get("request_timeout_seconds", 20))
    effective_run_id = run_id or f"run_{datetime.now(CAIRO_TZ).strftime('%Y%m%d_%H%M%S')}"

    if skip_scrape:
        summary = {"scraping_skipped": True, "run_id": effective_run_id}
    else:
        existing_urls = get_existing_canonical_urls()
        all_bronze = []
        all_silver = []
        source_failures: list[dict[str, str]] = []

        with ThreadPoolExecutor(max_workers=min(5, len(sources) or 1)) as pool:
            future_to_source = {
                pool.submit(
                    scrape_source,
                    source_config=src,
                    max_articles=max_arts,
                    fetch_full_text=fetch_full_text,
                    delay_seconds=min(delay_sec, 0.15),
                    timeout=timeout_sec,
                    run_id=effective_run_id,
                    existing_urls=existing_urls,
                ): src
                for src in sources
            }
            for fut in as_completed(future_to_source):
                src = future_to_source[fut]
                source_name = str(src.get("source_name") or "unnamed source")
                try:
                    bronze, silver = fut.result()
                except Exception as exc:
                    logger.exception("Newspaper source failed: %s", source_name)
                    source_failures.append(
                        {
                            "source_name": source_name,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:500],
                        }
                    )
                    continue
                all_bronze.extend(bronze)
                all_silver.extend(silver)

        if sources and len(source_failures) == len(sources):
            raise RuntimeError(
                f"All {len(sources)} configured newspaper sources raised errors; no data was ingested."
            )

        summary = save_scraped_data(all_bronze, all_silver, run_id=effective_run_id)
        summary["source_failures"] = source_failures

    if analyze:
        from src.llm_analyzer import run_gold_analysis_batch

        summary["analysis"] = run_gold_analysis_batch(max_articles_per_run=analysis_limit)

    if build_insights:
        from src.gold_features import run_gold_features_pipeline

        summary["gold_features"] = run_gold_features_pipeline()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape and process Egyptian news sources")
    parser.add_argument(
        "--urls",
        nargs="*",
        help="Optional URLs to scrape instead of configured sources",
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=0,
        help="Maximum articles per source (0 means unlimited)",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze new articles with the configured model after scraping",
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Use existing Silver/LLM files without contacting newspaper sites",
    )
    parser.add_argument(
        "--analysis-limit",
        type=int,
        default=30,
        help="Maximum pending articles to analyze (0 means all)",
    )
    parser.add_argument(
        "--insights",
        action="store_true",
        help="Build story clusters, digest, and alerts from current Gold data",
    )
    args = parser.parse_args()

    report = run_pipeline(
        custom_urls=args.urls,
        max_articles_per_source=args.max_articles,
        skip_scrape=args.skip_scrape,
        analyze=args.analyze,
        analysis_limit=args.analysis_limit,
        build_insights=args.insights,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
