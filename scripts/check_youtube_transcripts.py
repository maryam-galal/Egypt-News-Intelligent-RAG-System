"""Report cached metadata candidates without contacting YouTube or Cohere."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.youtube_transcript_acquisition import assess_cached_candidates  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Offline assessment of cached YouTube video metadata")
    parser.add_argument("--limit", type=int, default=5, help="shortlist size, 1 through 5")
    args = parser.parse_args()
    assessments = assess_cached_candidates(args.limit)
    print(json.dumps([assessment.as_dict() for assessment in assessments], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
