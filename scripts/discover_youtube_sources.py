"""Build a batch candidate inventory and optionally run explicit API searches."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.youtube_api_metadata import YouTubeDataAPIClient
from src.youtube_source_discovery import (
    DEFAULT_API_DISCOVERY_CACHE,
    DEFAULT_INVENTORY,
    load_publisher_first_inventory,
    purge_expired_api_discovery_cache,
    search_videos_for_source_leads,
    write_api_discovery_cache,
    write_research_inventory,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-discover Egypt-focused YouTube news source candidates.")
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--output", type=Path, default=Path("research/youtube_channel_scope/generated_candidate_inventory.csv"))
    parser.add_argument("--video-query", action="append", default=[], help="Explicit video-first YouTube search query; each query consumes one search.list request per page.")
    parser.add_argument("--max-results", type=int, default=50)
    parser.add_argument("--api-cache-dir", type=Path, default=DEFAULT_API_DISCOVERY_CACHE)
    args = parser.parse_args()

    if len(args.video_query) > 10:
        parser.error("At most 10 video queries per run; search.list has a separate daily quota bucket.")
    removed = purge_expired_api_discovery_cache(args.api_cache_dir)
    candidates = load_publisher_first_inventory(args.inventory)
    output = write_research_inventory(candidates, args.output)
    print(f"Publisher-first candidates normalized: {len(candidates)}")
    print(f"Research inventory written: {output}")
    print(f"Expired API discovery cache files removed: {removed}")

    if args.video_query:
        client = YouTubeDataAPIClient.from_local_config()
        total_requests = 0
        for query in args.video_query:
            result = search_videos_for_source_leads(client, query, max_results=args.max_results)
            path = write_api_discovery_cache(result, args.api_cache_dir)
            total_requests += 1
            print(f"Video-first query cached: {query!r}; video leads={len(result['videos'])}; cache={path}")
        print(f"Search requests made: {total_requests}; search.list quota bucket usage estimate: {total_requests}")
        print("API search results are discovery leads only; they were not merged into the research scores or registry.")
    else:
        print("No YouTube API request made. Use --video-query explicitly to run video-first discovery.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
