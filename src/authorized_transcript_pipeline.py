"""Explicit, local-file YouTube transcript registration, ingestion and indexing.

No YouTube requests are made here. Metadata comes only from the existing local
metadata cache, and transcript ingestion requires an independently reviewed DB
grant. Metadata registration never creates a permission grant.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol

import psycopg2
from psycopg2.extras import RealDictCursor

from src.db_loader import get_db_config
from src.documents import TextProvenance
from src.transcript_ingestion import AuthorizedTranscript, parse_authorized_transcript, parse_transcript_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_CACHE = PROJECT_ROOT / "data" / "youtube_api_metadata"
RAG_REQUIRED_OPERATIONS = frozenset({"retain", "embed", "retrieve", "display", "aggregate"})


def get_cached_video(video_id: str, *, cache_dir: Path = METADATA_CACHE,
                     now: datetime | None = None) -> dict[str, Any]:
    """Return a current metadata record from disk; never refreshes it."""
    current = now or datetime.now(timezone.utc)
    for path in Path(cache_dir).glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            videos = payload.get("videos", {})
            video = videos.get(video_id) if isinstance(videos, dict) else None
            if not isinstance(video, dict) or video.get("video_id") != video_id:
                continue
            expiry = datetime.fromisoformat(str(video.get("expires_at", "")).replace("Z", "+00:00"))
            if expiry.tzinfo is None or expiry <= current:
                raise ValueError("cached video metadata is expired or has no timezone")
            required = ("channel_id", "channel_title", "title", "published_at", "original_url", "metadata_refreshed_at")
            if any(not str(video.get(key) or "").strip() for key in required):
                raise ValueError("cached video metadata is incomplete")
            return dict(video)
        except (OSError, json.JSONDecodeError):
            continue
    raise ValueError(f"no current collected metadata exists for video_id={video_id!r}")


def register_metadata_source(video_id: str, *, db_config: Mapping[str, Any] | None = None,
                             cache_dir: Path = METADATA_CACHE) -> int:
    """Register source identity and metadata only; this function grants no rights."""
    video = get_cached_video(video_id, cache_dir=cache_dir)
    conn = psycopg2.connect(**dict(db_config or get_db_config()), connect_timeout=10)
    try:
        conn.set_client_encoding("UTF8")
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO content_sources(source_type, source_key, display_name)
                         VALUES ('youtube', %s, %s)
                         ON CONFLICT(source_type, source_key) DO UPDATE SET
                           display_name=EXCLUDED.display_name
                         RETURNING id""", (video["channel_id"], video["channel_title"]))
            source_id = cur.fetchone()[0]
            cur.execute("""INSERT INTO source_documents
                         (content_source_id, source_type, source_item_id, original_url, title,
                          published_at, language, processing_status, metadata_refreshed_at)
                         VALUES (%s, 'youtube', %s, %s, %s, %s::timestamptz, 'ar', 'metadata_only', %s::timestamptz)
                         ON CONFLICT(source_type, source_item_id) DO UPDATE SET
                           original_url=EXCLUDED.original_url, title=EXCLUDED.title,
                           published_at=EXCLUDED.published_at, language=EXCLUDED.language,
                           metadata_refreshed_at=EXCLUDED.metadata_refreshed_at,
                           processing_status=CASE WHEN source_documents.processing_status='indexed'
                                                  THEN source_documents.processing_status ELSE 'metadata_only' END,
                           updated_at=NOW()
                         RETURNING id""", (source_id, video_id, video["original_url"], video["title"],
                                            video["published_at"], video["metadata_refreshed_at"]))
            document_id = cur.fetchone()[0]
        conn.commit()
        return int(document_id)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _bundle_for_local_file(video: Mapping[str, Any], segments, grant: Mapping[str, Any],
                           provenance: str) -> AuthorizedTranscript:
    basis_to_provenance = {
        "creator_supplied": TextProvenance.CREATOR_PROVIDED_CAPTION.value,
        "licensed_provider": TextProvenance.LICENSED_PROVIDER_TRANSCRIPT.value,
        "other_documented": TextProvenance.ASR_FROM_AUTHORIZED_AUDIO.value,
    }
    selected_provenance = provenance or basis_to_provenance.get(str(grant["authorization_basis"]), "")
    record = {
        "source": {"video_id": video["video_id"], "original_url": video["original_url"],
                   "title": video["title"], "channel_name": video["channel_title"],
                   "channel_id": video["channel_id"], "published_at": video["published_at"],
                   "metadata_refreshed_at": video["metadata_refreshed_at"]},
        "transcript": {"language": "ar", "provenance": selected_provenance,
                       "segments": [{"sequence": s.sequence, "start_ms": s.start_ms, "end_ms": s.end_ms,
                                     "text": s.text, "speaker_label": s.speaker_label,
                                     "discourse_role": s.discourse_role.value} for s in segments]},
        "authorization": {"status": grant["authorization_status"], "basis": grant["authorization_basis"],
                          "grant_reference": grant["grant_reference"], "granted_by": grant["granted_by"],
                          "license_reference": grant["license_reference"],
                          "evidence_url": grant["authorization_evidence_url"],
                          "retention_policy": grant["retention_policy"],
                          "allowed_operations": list(grant["allowed_operations"] or []),
                          "expires_at": grant["expires_at"].isoformat() if grant["expires_at"] else None,
                          "retention_until": grant["retention_until"].isoformat() if grant["retention_until"] else None},
    }
    return parse_authorized_transcript(record)


def validate_reviewed_grant(grant: Mapping[str, Any], *, now: datetime | None = None) -> None:
    """Fail closed unless a reviewer-approved grant is live and covers this use."""
    current = now or datetime.now(timezone.utc)
    if grant.get("authorization_status") != "authorized" or grant.get("revoked_at") is not None:
        raise PermissionError("grant is not currently authorized")
    if not grant.get("reviewed_by") or not grant.get("reviewed_at"):
        raise PermissionError("grant must have a reviewer and review timestamp")
    if grant.get("expires_at") and grant["expires_at"] <= current:
        raise PermissionError("grant has expired")
    if grant.get("retention_until") and grant["retention_until"] <= current:
        raise PermissionError("retention period has expired")
    operations = set(grant.get("allowed_operations") or [])
    if not RAG_REQUIRED_OPERATIONS.issubset(operations):
        missing = ", ".join(sorted(RAG_REQUIRED_OPERATIONS - operations))
        raise PermissionError(f"grant lacks required transcript/RAG operations: {missing}")
    required_fields = ("grant_reference", "granted_by", "authorization_basis",
                       "license_reference", "authorization_evidence_url", "retention_policy")
    if any(not grant.get(field) for field in required_fields):
        raise PermissionError("grant is missing documented authorization or retention fields")


def ingest_local_transcript(video_id: str, transcript_path: str | Path, grant_reference: str, *,
                            provenance: str = "", db_config: Mapping[str, Any] | None = None,
                            cache_dir: Path = METADATA_CACHE) -> dict[str, int]:
    """Persist one explicitly authorized local transcript idempotently."""
    video = get_cached_video(video_id, cache_dir=cache_dir)
    segments = parse_transcript_file(transcript_path)
    if not segments:
        raise ValueError("transcript contains no segments")
    if not any("\u0600" <= char <= "\u06ff" for segment in segments for char in segment.text):
        raise ValueError("Arabic transcript text is required for this ingestion workflow")
    config = dict(db_config or get_db_config())
    conn = psycopg2.connect(**config, cursor_factory=RealDictCursor, connect_timeout=10)
    run_key = f"youtube-transcript:{video_id}:{uuid.uuid4()}"
    run_id = None
    try:
        conn.set_client_encoding("UTF8")
        with conn.cursor() as cur:
            cur.execute("""SELECT id, content_source_id, original_url FROM source_documents
                           WHERE source_type='youtube' AND source_item_id=%s FOR UPDATE""", (video_id,))
            source_doc = cur.fetchone()
            if not source_doc:
                raise ValueError("video metadata source is not registered; run metadata registration first")
            if source_doc["original_url"] != video["original_url"]:
                raise PermissionError("cached metadata URL differs from the registered source document")
            cur.execute("""SELECT id, authorization_status, allowed_operations, revoked_at, expires_at,
                                  retention_until, reviewed_by, reviewed_at, granted_by,
                                  authorization_basis, license_reference, authorization_evidence_url,
                                  retention_policy, grant_reference
                           FROM document_permissions
                           WHERE source_document_id=%s AND grant_reference=%s FOR UPDATE""",
                        (source_doc["id"], grant_reference))
            row = cur.fetchone()
            if not row:
                raise PermissionError("no matching pre-existing permission grant; no grant is created by ingestion")
            grant = dict(row)
            validate_reviewed_grant(grant)
            bundle = _bundle_for_local_file(video, segments, grant, provenance)
            cur.execute("""INSERT INTO ingestion_runs(run_key, content_source_id, discovery_method,
                         status, discovered_count) VALUES (%s, %s, 'authorized_local_transcript', 'running', 1)
                         RETURNING id""", (run_key, source_doc["content_source_id"]))
            run_id = cur.fetchone()["id"]
        conn.commit()

        with conn.cursor() as cur:
            cur.execute("""INSERT INTO document_transcripts
                         (source_document_id, permission_id, provenance, language, transcript_sha256, is_active)
                         VALUES (%s, %s, %s, 'ar', %s, TRUE)
                         ON CONFLICT(source_document_id, permission_id, transcript_sha256) DO NOTHING
                         RETURNING id""", (source_doc["id"], grant["id"], bundle.text.provenance.value,
                                            bundle.transcript_sha256))
            inserted = cur.fetchone()
            if inserted:
                transcript_id = inserted["id"]
            else:
                cur.execute("""SELECT id FROM document_transcripts WHERE source_document_id=%s
                               AND permission_id=%s AND transcript_sha256=%s FOR UPDATE""",
                            (source_doc["id"], grant["id"], bundle.transcript_sha256))
                transcript_id = cur.fetchone()["id"]
            cur.execute("UPDATE document_transcripts SET is_active=FALSE WHERE source_document_id=%s AND id<>%s",
                        (source_doc["id"], transcript_id))
            cur.execute("UPDATE document_transcripts SET is_active=TRUE WHERE id=%s", (transcript_id,))
            for segment in bundle.text.segments:
                cur.execute("""INSERT INTO document_transcript_segments
                             (transcript_id, sequence, start_ms, end_ms, speaker_label, discourse_role, segment_text)
                             VALUES (%s, %s, %s, %s, %s, %s, %s)
                             ON CONFLICT(transcript_id, sequence) DO NOTHING""",
                            (transcript_id, segment.sequence, segment.start_ms, segment.end_ms,
                             segment.speaker_label, segment.discourse_role.value, segment.text))
            # The existing RAG schema anchors chunks to analyzed_articles. Insert a
            # minimal new anchor only; never update or take over an existing row.
            cur.execute("""INSERT INTO analyzed_articles
                         (canonical_url, source_name, title, published_at, category, tone,
                          summary_generated, analysis_status, source_document_id)
                         VALUES (%s, %s, %s, %s, 'youtube', NULL, '', 'completed', %s)
                         ON CONFLICT(canonical_url) DO NOTHING""",
                        (video["original_url"], video["channel_title"], video["title"],
                         video["published_at"], source_doc["id"]))
            cur.execute("SELECT id, source_document_id FROM analyzed_articles WHERE canonical_url=%s FOR UPDATE",
                        (video["original_url"],))
            article = cur.fetchone()
            if not article or article["source_document_id"] != source_doc["id"]:
                raise ValueError("video URL belongs to a different Gold document; refusing to modify it")
            cur.execute("UPDATE source_documents SET processing_status='transcript_ready', updated_at=NOW() WHERE id=%s",
                        (source_doc["id"],))
            cur.execute("""UPDATE ingestion_runs SET status='completed', processed_count=1,
                         finished_at=NOW() WHERE id=%s""", (run_id,))
        conn.commit()
        return {"source_document_id": int(source_doc["id"]), "transcript_id": int(transcript_id),
                "article_id": int(article["id"]), "segments": len(bundle.text.segments), "run_id": int(run_id)}
    except Exception as exc:
        conn.rollback()
        if run_id is not None:
            try:
                with conn.cursor() as cur:
                    cur.execute("""UPDATE ingestion_runs SET status='failed', error_count=1,
                                 error_summary=%s, finished_at=NOW() WHERE id=%s""",
                                (str(exc)[:1000], run_id))
                conn.commit()
            except Exception:
                conn.rollback()
        raise
    finally:
        conn.close()


def _split_long_segment_text(text: str, *, max_words: int = 200, overlap_words: int = 25) -> list[str]:
    """Split oversized transcript segments (e.g. 9-minute ASR or untimed text) into
    searchable overlapping sub-chunks so multilingual embeddings do not truncate."""
    words = str(text or "").split()
    if len(words) <= max_words:
        return [str(text or "").strip()] if str(text or "").strip() else []
    step = max(1, max_words - overlap_words)
    parts: list[str] = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + max_words]).strip()
        if piece:
            parts.append(piece)
        if start + max_words >= len(words):
            break
    return parts


def build_transcript_chunks(article_id: int, source_name: str, published_at: Any,
                            transcript_id: int, segments: list[Mapping[str, Any]],
                            *, max_words_per_chunk: int = 200) -> list[dict[str, Any]]:
    """Chunk formatter preserving real timestamps, speaker/role metadata, and provenance.

    Short caption segments stay 1:1 with ``chunk_index = 100 + sequence``.
    Oversized segments (> ``max_words_per_chunk`` words, such as 9-minute Cohere
    blocks or untimed publisher transcripts) are sub-chunked with overlap while
    retaining the segment's real ``[start_ms, end_ms]`` bounds (never fabricating
    per-word timestamps).
    """
    chunks: list[dict[str, Any]] = []
    next_index = 100
    for s in segments:
        seq_index = 100 + int(s["sequence"])
        base_index = max(next_index, seq_index)
        parts = _split_long_segment_text(str(s.get("segment_text") or ""), max_words=max_words_per_chunk)
        if not parts:
            parts = [str(s.get("segment_text") or "")]
        start_label = s["start_ms"] if s["start_ms"] is not None else "?"
        end_label = s["end_ms"] if s["end_ms"] is not None else "?"
        speaker = s.get("speaker_label") or "unknown speaker"
        role = s["discourse_role"]
        for offset, part in enumerate(parts):
            chunk_idx = base_index + offset
            chunks.append({
                "article_id": article_id,
                "chunk_index": chunk_idx,
                "chunk_type": "transcript_evidence",
                "chunk_text": f"[{start_label}-{end_label} ms][{role}][{speaker}] {part}",
                "governorate": None,
                "category": "youtube",
                "source_name": source_name,
                "published_at": published_at,
                "transcript_id": transcript_id,
                "evidence_start_ms": s["start_ms"],
                "evidence_end_ms": s["end_ms"],
                "discourse_role": role,
            })
            next_index = chunk_idx + 1
    return chunks


def index_authorized_transcript(video_id: str, *, db_config: Mapping[str, Any] | None = None,
                                embedder=None) -> dict[str, int]:
    """Index only the current authorized transcript for one video."""
    config = dict(db_config or get_db_config())
    conn = psycopg2.connect(**config, cursor_factory=RealDictCursor, connect_timeout=10)
    try:
        with conn.cursor() as cur:
            cur.execute("""SELECT aa.id AS article_id, aa.source_name, aa.published_at,
                                  dt.id AS transcript_id, s.sequence, s.start_ms, s.end_ms,
                                  s.discourse_role, s.speaker_label, s.segment_text
                           FROM source_documents sd
                           JOIN analyzed_articles aa ON aa.source_document_id=sd.id
                           JOIN document_transcripts dt ON dt.source_document_id=sd.id AND dt.is_active
                           JOIN document_permissions dp ON dp.id=dt.permission_id
                           JOIN document_transcript_segments s ON s.transcript_id=dt.id
                           WHERE sd.source_type='youtube' AND sd.source_item_id=%s
                             AND dp.authorization_status='authorized' AND dp.revoked_at IS NULL
                             AND dp.reviewed_by IS NOT NULL AND dp.reviewed_at IS NOT NULL
                             AND (dp.expires_at IS NULL OR dp.expires_at>NOW())
                             AND (dp.retention_until IS NULL OR dp.retention_until>NOW())
                             AND dp.allowed_operations @> '[\"retain\",\"embed\",\"retrieve\",\"display\",\"aggregate\"]'::jsonb
                             AND aa.id IN (SELECT id FROM eligible_gold_articles)
                           ORDER BY s.sequence""", (video_id,))
            rows = [dict(r) for r in cur.fetchall()]
        if not rows:
            raise PermissionError("no active transcript with a currently reviewed RAG grant was found")
        transcript_id = int(rows[0]["transcript_id"])
        if any(int(row["transcript_id"]) != transcript_id for row in rows):
            raise RuntimeError("more than one active transcript was returned")
        chunks = build_transcript_chunks(rows[0]["article_id"], rows[0]["source_name"], rows[0]["published_at"],
                                         transcript_id, rows)
        embed = embedder
        if embed is None:
            from src.rag_engine import embed_texts_ollama
            embed = embed_texts_ollama
        vectors = embed([chunk["chunk_text"] for chunk in chunks])
        if len(vectors) != len(chunks) or any(not vector for vector in vectors):
            raise RuntimeError("embedding service returned incomplete transcript vectors")
        with conn.cursor() as cur:
            cur.execute("""SELECT dp.id FROM source_documents sd
                           JOIN document_transcripts dt ON dt.source_document_id=sd.id AND dt.id=%s AND dt.is_active
                           JOIN document_permissions dp ON dp.id=dt.permission_id
                           WHERE sd.source_item_id=%s AND dp.authorization_status='authorized'
                             AND dp.reviewed_by IS NOT NULL AND dp.reviewed_at IS NOT NULL
                             AND dp.revoked_at IS NULL AND (dp.expires_at IS NULL OR dp.expires_at>NOW())
                             AND (dp.retention_until IS NULL OR dp.retention_until>NOW())
                             AND dp.allowed_operations @> '[\"retain\",\"embed\",\"retrieve\",\"display\",\"aggregate\"]'::jsonb
                           FOR UPDATE OF dp""", (transcript_id, video_id))
            if not cur.fetchone():
                raise PermissionError("transcript authorization changed before index persistence")
            article_id = chunks[0]["article_id"]
            cur.execute("UPDATE article_chunks SET is_active=FALSE WHERE article_id=%s AND transcript_id IS NOT NULL AND transcript_id<>%s",
                        (article_id, transcript_id))
            for chunk, vector in zip(chunks, vectors):
                cur.execute("""INSERT INTO article_chunks
                             (article_id, chunk_index, chunk_type, chunk_text, governorate,
                              category, source_name, published_at, embedding, transcript_id,
                              evidence_start_ms, evidence_end_ms, discourse_role, is_active, updated_at)
                             VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,TRUE,NOW())
                             ON CONFLICT(article_id, chunk_index) DO UPDATE SET
                               chunk_type=EXCLUDED.chunk_type,
                               embedding=EXCLUDED.embedding,
                               chunk_text=EXCLUDED.chunk_text, category=EXCLUDED.category,
                               source_name=EXCLUDED.source_name, published_at=EXCLUDED.published_at,
                               transcript_id=EXCLUDED.transcript_id,
                               evidence_start_ms=EXCLUDED.evidence_start_ms,
                               evidence_end_ms=EXCLUDED.evidence_end_ms,
                               discourse_role=EXCLUDED.discourse_role, is_active=TRUE, updated_at=NOW()""",
                            (chunk["article_id"], chunk["chunk_index"], chunk["chunk_type"], chunk["chunk_text"],
                             chunk["governorate"], chunk["category"], chunk["source_name"], chunk["published_at"],
                             vector, chunk["transcript_id"], chunk["evidence_start_ms"], chunk["evidence_end_ms"],
                             chunk["discourse_role"]))
            cur.execute("UPDATE source_documents SET processing_status='indexed', updated_at=NOW() WHERE source_item_id=%s AND source_type='youtube'",
                        (video_id,))
        conn.commit()
        return {"transcript_id": transcript_id, "chunks_indexed": len(chunks)}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


class TranscriptionProvider(Protocol):
    """Optional provider contract only; no URL, SDK, or network implementation."""
    def transcribe_authorized_file(self, media_path: Path, *, language: str) -> list[dict[str, Any]]:
        """Return timed segments from an already authorized local media file."""
        ...
