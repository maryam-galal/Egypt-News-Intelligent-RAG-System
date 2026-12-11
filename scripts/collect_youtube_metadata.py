"""Manual, metadata-only YouTube Data API collection for one channel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.youtube_api_metadata import (
    YouTubeApiError,
    YouTubeConfigurationError,
    YouTubeDataAPIClient,
    DEFAULT_CACHE_DIR,
    collect_channel_metadata,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect public video metadata for one YouTube channel.")
    parser.add_argument("--channel-id", required=True)
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--refresh-known", action="store_true", help="Refresh metadata for cached video IDs.")
    parser.add_argument("--cache-dir", help="Override the default per-channel metadata cache directory.")
    parser.add_argument("--include-videos", action="store_true", help="Include video metadata in the command output.")
    args = parser.parse_args()

    try:
        client = YouTubeDataAPIClient.from_local_config()
        report = collect_channel_metadata(
            args.channel_id,
            days=args.days,
            max_videos=args.max_videos,
            refresh_known=args.refresh_known,
            client=client,
            cache_dir=Path(args.cache_dir) if args.cache_dir else DEFAULT_CACHE_DIR,
        )
        output = report.as_dict()
        if not args.include_videos:
            output.pop("videos", None)
        print(json.dumps(output, ensure_ascii=True, indent=2))
        return 0
    except YouTubeConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except YouTubeApiError as exc:
        print(json.dumps({
            "status": "failed",
            "method": exc.method,
            "reason": exc.reason,
            "api_requests": client.request_count if "client" in locals() else 0,
            "estimated_quota_units": client.request_count if "client" in locals() else 0,
            "failures": [{"method": exc.method, "reason": exc.reason}],
        }, ensure_ascii=True, indent=2), file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"Collection failed: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
