"""Manage one authorized local transcript without calling any external service.

Examples:
  python scripts/authorized_transcript.py register --video-id VIDEO_ID
  # After a trusted reviewer records a grant in document_permissions:
  python scripts/authorized_transcript.py ingest --video-id VIDEO_ID --file PATH --grant-reference REF
  python scripts/authorized_transcript.py index --video-id VIDEO_ID
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.authorized_transcript_pipeline import (  # noqa: E402
    index_authorized_transcript,
    ingest_local_transcript,
    register_metadata_source,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest only locally supplied, explicitly authorized transcripts")
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("register", help="register cached source metadata only; does not create a grant")
    register.add_argument("--video-id", required=True)
    ingest = commands.add_parser("ingest", help="persist one transcript under a pre-reviewed DB grant")
    ingest.add_argument("--video-id", required=True)
    ingest.add_argument("--file", required=True, type=Path)
    ingest.add_argument("--grant-reference", required=True)
    ingest.add_argument("--provenance", default="", choices=("", "creator_provided_caption", "licensed_provider_transcript", "asr_from_authorized_audio", "public_youtube_transcript_ui"))
    index = commands.add_parser("index", help="index only the video's active authorized transcript")
    index.add_argument("--video-id", required=True)
    args = parser.parse_args()
    if args.command == "register":
        result = {"source_document_id": register_metadata_source(args.video_id)}
    elif args.command == "ingest":
        result = ingest_local_transcript(args.video_id, args.file, args.grant_reference, provenance=args.provenance)
    else:
        result = index_authorized_transcript(args.video_id)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
