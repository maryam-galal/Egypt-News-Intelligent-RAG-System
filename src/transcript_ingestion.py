"""File-based adapter for creator-supplied or explicitly licensed transcripts.

This module performs no YouTube network requests and accepts no media files.
It validates transcript text and its documented permission scope only.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

import psycopg2
from psycopg2.extras import Json

from src.documents import (
    AuthorizationBasis,
    DocumentText,
    EvidenceReference,
    PermissionGrant,
    PermissionOperation,
    ProcessingStatus,
    SourceDocument,
    SourceType,
    TextProvenance,
    TranscriptDiscourseRole,
    TranscriptSegment,
    to_legacy_article_input,
)


_ALLOWED_PROVENANCE = {
    TextProvenance.CREATOR_PROVIDED_CAPTION,
    TextProvenance.LICENSED_PROVIDER_TRANSCRIPT,
    TextProvenance.ASR_FROM_AUTHORIZED_AUDIO,
    TextProvenance.PUBLIC_YOUTUBE_TRANSCRIPT_UI,
}


@dataclass(frozen=True, slots=True)
class AuthorizedTranscript:
    document: SourceDocument
    text: DocumentText
    grant: PermissionGrant

    def __post_init__(self) -> None:
        if self.document.source_type is not SourceType.YOUTUBE:
            raise ValueError("transcript documents must have source_type=youtube")
        if self.text.kind != "transcript" or self.text.provenance not in _ALLOWED_PROVENANCE:
            raise ValueError("unsupported transcript provenance")
        if not self.text.segments:
            raise ValueError("timestamped transcript segments are required")
        if self.text.grant_reference != self.grant.grant_reference:
            raise PermissionError("transcript and authorization grant references do not match")
        if self.grant.authorization_basis is None:
            raise PermissionError("documented authorization basis is required")
        if not self.grant.license_reference or not self.grant.authorization_evidence_url:
            raise PermissionError("license reference and authorization evidence URL are required")
        if not self.grant.allows(PermissionOperation.RETAIN):
            raise PermissionError("active authorization must explicitly allow retain")

        expected_basis = _expected_authorization_basis(self.text.provenance)
        if self.grant.authorization_basis is not expected_basis:
            raise PermissionError("authorization basis does not match transcript provenance")

        timestamped = [segment.start_ms is not None for segment in self.text.segments]
        if any(timestamped) and not all(timestamped):
            raise ValueError("transcript segments must be uniformly timed or uniformly untimed")
        previous_start = -1
        previous_sequence = -1
        for segment in self.text.segments:
            if segment.sequence > 32667:
                raise ValueError("transcript sequence exceeds the safe RAG chunk-index range")
            if segment.sequence <= previous_sequence:
                raise ValueError("transcript segments must be ordered by sequence")
            if segment.start_ms is not None and segment.start_ms < previous_start:
                raise ValueError("timed transcript segments must be ordered by timestamp")
            previous_sequence = segment.sequence
            if segment.start_ms is not None:
                previous_start = segment.start_ms

    @property
    def timestamps_available(self) -> bool:
        return self.text.timestamps_available

    @property
    def transcript_sha256(self) -> str:
        value = "\n".join(
            f"{s.sequence}\t{s.start_ms if s.start_ms is not None else '?'}\t"
            f"{s.end_ms if s.end_ms is not None else '?'}\t"
            f"{s.speaker_label or ''}\t{s.discourse_role.value}\t{s.text}"
            for s in self.text.segments
        )
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def analyzer_input(self) -> dict[str, Any]:
        self.text.require_permission(self.document, PermissionOperation.ANALYZE, self.grant)
        if self.text.provenance not in _ALLOWED_PROVENANCE:
            raise PermissionError("transcript provenance is not eligible for analysis")
        return to_legacy_article_input(self.document, self.text, grant=self.grant)


def _parse_datetime(value: Any, field_name: str, *, required: bool = False) -> datetime | None:
    if value in (None, ""):
        if required:
            raise ValueError(f"{field_name} is required")
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO-8601 string") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone")
    return parsed


def _expected_authorization_basis(provenance: TextProvenance) -> AuthorizationBasis:
    if provenance is TextProvenance.CREATOR_PROVIDED_CAPTION:
        return AuthorizationBasis.CREATOR_SUPPLIED
    if provenance is TextProvenance.LICENSED_PROVIDER_TRANSCRIPT:
        return AuthorizationBasis.LICENSED_PROVIDER
    return AuthorizationBasis.OTHER_DOCUMENTED


def _validate_video_url(video_id: str, original_url: str) -> None:
    parsed = urlparse(original_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in {
        "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"
    }:
        raise ValueError("original_url must be an HTTPS YouTube video URL supplied by the rights holder")
    if host == "youtu.be":
        url_video_id = parsed.path.strip("/").split("/")[0]
    elif parsed.path == "/watch":
        url_video_id = (parse_qs(parsed.query).get("v") or [""])[0]
    else:
        parts = [part for part in parsed.path.split("/") if part]
        url_video_id = parts[1] if len(parts) >= 2 and parts[0] in {"embed", "shorts", "live"} else ""
    if not url_video_id or url_video_id != video_id:
        raise ValueError("video_id must match the ID in original_url")


_TIMESTAMP_RE = re.compile(
    r"^(?:(\d{1,3}):)?([0-5]?\d):([0-5]?\d)[,.](\d{1,3})$|^([0-5]?\d):([0-5]?\d)[,.](\d{1,3})$"
)
_TIMED_TEXT_RE = re.compile(
    r"^\s*(\d{1,3}:[0-5]?\d:[0-5]?\d[,.]\d{1,3})\s*-->\s*"
    r"(\d{1,3}:[0-5]?\d:[0-5]?\d[,.]\d{1,3})(?:\s+.*)?\s*$"
)
_START_ONLY_TEXT_RE = re.compile(r"^(0|[1-9]\d*) seconds:\s*(.*?)\s*$", re.IGNORECASE)


def normalize_transcript_text(value: str) -> str:
    """Normalize Unicode and whitespace without transliterating Arabic letters."""
    value = unicodedata.normalize("NFC", str(value or ""))
    value = html.unescape(value)
    value = re.sub(r"<[^>]*>", " ", value)
    value = value.replace("\ufeff", "").replace("\x00", "")
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Cf" or ch in "\u200c\u200d")
    return " ".join(value.split()).strip()


def _timestamp_to_ms(value: str) -> int:
    parts = value.strip().replace(",", ".").split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"invalid subtitle timestamp: {value!r}")
    clock_parts = parts[-1].split(".")
    if len(clock_parts) != 2 or not clock_parts[1].isdigit() or not 1 <= len(clock_parts[1]) <= 3:
        raise ValueError(f"invalid subtitle timestamp: {value!r}")
    try:
        if len(parts) == 3:
            hours, minutes = int(parts[0]), int(parts[1])
        else:
            hours, minutes = 0, int(parts[0])
        seconds = int(clock_parts[0])
    except ValueError as exc:
        raise ValueError(f"invalid subtitle timestamp: {value!r}") from exc
    if hours < 0 or not 0 <= minutes <= 59 or not 0 <= seconds <= 59:
        raise ValueError(f"invalid subtitle timestamp: {value!r}")
    millis_text = clock_parts[1]
    milliseconds = int(millis_text.ljust(3, "0"))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + milliseconds


def _subtitle_cues_from_text(content: str, suffix: str) -> list[dict[str, Any]]:
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cues: list[dict[str, Any]] = []
    if suffix == ".txt":
        blocks = re.split(r"\n\s*\n", content.replace("\r\n", "\n").replace("\r", "\n"))
        for block in blocks:
            rows = [line.strip() for line in block.splitlines() if line.strip()]
            if not rows:
                continue
            start_only = _START_ONLY_TEXT_RE.match(rows[0])
            if start_only:
                text = normalize_transcript_text(" ".join([start_only.group(2), *rows[1:]]))
                if not text:
                    raise ValueError("TXT transcript timestamp must be followed by text")
                cues.append({"start_ms": int(start_only.group(1)) * 1000, "end_ms": None, "text": text, "speaker_label": None})
                continue
            header = _TIMED_TEXT_RE.match(rows[0])
            if not header:
                raise ValueError("TXT transcripts need explicit 'start --> end' or 'N seconds:' timestamps for every segment")
            text = normalize_transcript_text(" ".join(rows[1:]))
            if not text:
                continue
            start_ms, end_ms = _timestamp_to_ms(header.group(1)), _timestamp_to_ms(header.group(2))
            cues.append({"start_ms": start_ms, "end_ms": end_ms, "text": text, "speaker_label": None})
        return cues

    if suffix == ".vtt":
        normalized = []
        skip_block = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(("NOTE", "STYLE", "REGION")):
                skip_block = True
                normalized.append("")
            elif not stripped:
                skip_block = False
                normalized.append("")
            elif stripped.startswith("WEBVTT") or skip_block:
                normalized.append("")
            else:
                normalized.append(line)
        lines = normalized

    blocks = re.split(r"\n\s*\n", "\n".join(lines))
    for block in blocks:
        rows = [line.strip() for line in block.splitlines() if line.strip()]
        if not rows:
            continue
        timestamp_index = next((i for i, line in enumerate(rows[:2]) if "-->" in line), None)
        if timestamp_index is None:
            continue
        times = rows[timestamp_index].split("-->", 1)
        start_ms = _timestamp_to_ms(times[0].strip())
        end_token = times[1].strip().split()[0]
        end_ms = _timestamp_to_ms(end_token)
        raw_text = " ".join(rows[timestamp_index + 1 :])
        raw_text = re.sub(r"\{\\an\d+\}", " ", raw_text)
        speaker = None
        voice_match = re.search(r"<v(?:\.[^ >]+)?\s+([^>]+)>", raw_text, flags=re.IGNORECASE)
        if voice_match:
            speaker = normalize_transcript_text(voice_match.group(1)) or None
        text = normalize_transcript_text(raw_text)
        if text:
            cues.append({"start_ms": start_ms, "end_ms": end_ms, "text": text, "speaker_label": speaker})
    return cues


def _group_subtitle_cues(cues: list[dict[str, Any]], *, max_chars: int = 420, max_gap_ms: int = 1200) -> tuple[TranscriptSegment, ...]:
    grouped: list[dict[str, Any]] = []
    for cue in cues:
        start_ms, end_ms, text = cue["start_ms"], cue["end_ms"], normalize_transcript_text(cue["text"])
        if start_ms < 0 or (end_ms is not None and end_ms < start_ms) or not text:
            raise ValueError("subtitle timestamps or text are invalid")
        prior = grouped[-1] if grouped else None
        should_join = (
            prior is not None
            and cue.get("speaker_label") == prior.get("speaker_label")
            and prior["end_ms"] is not None and end_ms is not None
            and 0 <= start_ms - prior["end_ms"] <= max_gap_ms
            and len(prior["text"]) + len(text) + 1 <= max_chars
        )
        if should_join:
            prior["end_ms"] = max(prior["end_ms"], end_ms)
            prior["text"] = f"{prior['text']} {text}"
        else:
            grouped.append({**cue, "text": text})
    return tuple(
        TranscriptSegment(
            sequence=index,
            start_ms=int(cue["start_ms"]),
            end_ms=int(cue["end_ms"]) if cue["end_ms"] is not None else None,
            text=cue["text"],
            speaker_label=cue.get("speaker_label"),
            discourse_role=TranscriptDiscourseRole.UNKNOWN,
        )
        for index, cue in enumerate(grouped)
    )


def segments_from_cues(cues: list[dict[str, Any]], *, max_chars: int = 420,
                       max_gap_ms: int = 1200) -> tuple[TranscriptSegment, ...]:
    """Public wrapper around the existing subtitle grouping rules."""
    return _group_subtitle_cues(cues, max_chars=max_chars, max_gap_ms=max_gap_ms)


def parse_transcript_content(content: str, suffix: str, *, max_bytes: int = 25_000_000) -> tuple[TranscriptSegment, ...]:
    """Parse transcript text already held in memory (VTT/SRT/TXT)."""
    normalized_suffix = suffix.lower()
    if normalized_suffix not in {".txt", ".srt", ".vtt"}:
        raise ValueError("transcript content must use .txt, .srt, or .vtt")
    if len(content.encode("utf-8")) > max_bytes:
        raise ValueError(f"transcript content exceeds the {max_bytes}-byte limit")
    cues = _subtitle_cues_from_text(content, normalized_suffix)
    segments = _group_subtitle_cues(cues)
    if not segments:
        raise ValueError("transcript content contains no timestamped text")
    if any(current.start_ms < previous.start_ms for previous, current in zip(segments, segments[1:])):
        raise ValueError("transcript timestamps must be ordered")
    return segments


def parse_transcript_file(path: str | Path, *, max_bytes: int = 25_000_000) -> tuple[TranscriptSegment, ...]:
    """Parse local TXT (explicitly timed), SRT, or VTT captions; no network access."""
    source_path = Path(path)
    suffix = source_path.suffix.lower()
    if suffix not in {".txt", ".srt", ".vtt"}:
        raise ValueError("transcript files must use .txt, .srt, or .vtt")
    if source_path.stat().st_size > max_bytes:
        raise ValueError(f"transcript file exceeds the {max_bytes}-byte limit")
    content = source_path.read_text(encoding="utf-8-sig")
    return parse_transcript_content(content, suffix, max_bytes=max_bytes)


def parse_authorized_transcript(record: Mapping[str, Any], *, now: datetime | None = None) -> AuthorizedTranscript:
    """Validate one caller-supplied JSON record without fetching external data."""

    if not isinstance(record, Mapping):
        raise ValueError("transcript record must be an object")
    source = record.get("source")
    transcript = record.get("transcript")
    authorization = record.get("authorization")
    if not all(isinstance(part, Mapping) for part in (source, transcript, authorization)):
        raise ValueError("source, transcript, and authorization objects are required")

    video_id = str(source.get("video_id") or source.get("source_id") or "").strip()
    original_url = str(source.get("original_url") or "").strip()
    title = str(source.get("title") or "").strip()
    channel_name = str(source.get("channel_name") or "").strip()
    if not video_id or not title or not channel_name:
        raise ValueError("video_id, title, and channel_name are required")
    _validate_video_url(video_id, original_url)

    language = str(transcript.get("language") or source.get("language") or "").strip()
    if language.lower() not in {"ar", "ara", "arabic"} and not language.lower().startswith("ar-"):
        raise ValueError("an Arabic language tag is required")
    if language.casefold() != "ar" and not language.casefold().startswith("ar-"):
        raise ValueError("only Arabic transcript input is accepted")

    raw_segments = transcript.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("transcript.segments must be a non-empty list")
    declared_timestamps = transcript.get("timestamps_available")
    if declared_timestamps is not None and not isinstance(declared_timestamps, bool):
        raise ValueError("transcript.timestamps_available must be a boolean when supplied")
    segments: list[TranscriptSegment] = []
    for index, raw in enumerate(raw_segments):
        if not isinstance(raw, Mapping):
            raise ValueError(f"transcript segment {index} must be an object")
        sequence = raw.get("sequence", index)
        start_ms = raw.get("start_ms")
        end_ms = raw.get("end_ms")
        invalid_end = end_ms is not None and (not isinstance(end_ms, int) or isinstance(end_ms, bool))
        invalid_start = start_ms is not None and (not isinstance(start_ms, int) or isinstance(start_ms, bool))
        if not isinstance(sequence, int) or isinstance(sequence, bool) or invalid_start or invalid_end:
            raise ValueError(f"transcript segment {index} requires integer sequence and optional integer timestamps")
        if declared_timestamps is True and start_ms is None:
            raise ValueError(f"transcript segment {index} requires start_ms when timestamps_available=True")
        if declared_timestamps is False and (start_ms is not None or end_ms is not None):
            raise ValueError(f"transcript segment {index} cannot carry offsets when timestamps_available=False")
        if start_ms is None and end_ms is not None:
            raise ValueError(f"transcript segment {index} cannot set end_ms without start_ms")
        if sequence > 32667:
            raise ValueError("transcript sequence exceeds the safe RAG chunk-index range")
        try:
            role = TranscriptDiscourseRole(raw.get("discourse_role") or TranscriptDiscourseRole.UNKNOWN)
        except ValueError as exc:
            raise ValueError(f"transcript segment {index} has an unsupported discourse_role") from exc
        segments.append(
            TranscriptSegment(
                sequence=sequence,
                start_ms=start_ms,
                end_ms=end_ms,
                text=str(raw.get("text") or ""),
                speaker_label=(str(raw["speaker_label"]).strip() or None) if raw.get("speaker_label") is not None else None,
                discourse_role=role,
            )
        )

    observed_timestamps = [segment.start_ms is not None for segment in segments]
    if any(observed_timestamps) and not all(observed_timestamps):
        raise ValueError("transcript segments must be uniformly timed or uniformly untimed")
    if declared_timestamps is not None and declared_timestamps != all(observed_timestamps):
        raise ValueError("transcript.timestamps_available does not match the supplied segment offsets")

    provenance = TextProvenance(transcript.get("provenance") or "")
    if provenance not in _ALLOWED_PROVENANCE:
        raise ValueError("transcript provenance must identify its documented text source")
    transcript_text = "\n".join(segment.text for segment in segments)
    provided_text = transcript.get("text")
    if provided_text is not None and " ".join(str(provided_text).split()) != " ".join(transcript_text.split()):
        raise ValueError("transcript.text must match the ordered timestamped segment text")

    authorization_status = authorization.get("status")
    if authorization_status != "authorized":
        raise PermissionError("transcript requires authorization.status='authorized'")
    reference = str(authorization.get("grant_reference") or "").strip()
    granted_by = str(authorization.get("granted_by") or "").strip()
    license_reference = str(authorization.get("license_reference") or "").strip()
    evidence_url = str(authorization.get("evidence_url") or "").strip()
    if not all((reference, granted_by, license_reference, evidence_url)):
        raise PermissionError("grant_reference, granted_by, license_reference, and evidence_url are required")
    evidence_parsed = urlparse(evidence_url)
    if evidence_parsed.scheme != "https" or not evidence_parsed.netloc:
        raise PermissionError("authorization evidence must be an HTTPS URL")
    if not authorization.get("retention_policy"):
        raise PermissionError("an explicit retention_policy is required")

    try:
        basis = AuthorizationBasis(authorization.get("basis"))
        operations = frozenset(PermissionOperation(value) for value in authorization.get("allowed_operations", []))
    except ValueError as exc:
        raise PermissionError("authorization basis or allowed operation is invalid") from exc
    basis_expected = _expected_authorization_basis(provenance)
    if basis is not basis_expected:
        raise PermissionError("authorization basis does not match the transcript provider")

    current = now or datetime.now(timezone.utc)
    expires_at = _parse_datetime(authorization.get("expires_at"), "authorization.expires_at")
    retention_until = _parse_datetime(authorization.get("retention_until"), "authorization.retention_until")
    if expires_at is not None and expires_at <= current:
        raise PermissionError("transcript authorization has expired")
    if retention_until is not None and retention_until <= current:
        raise PermissionError("transcript retention period has expired")
    if authorization.get("retention_policy") == "until" and retention_until is None:
        raise PermissionError("retention_until is required by retention_policy='until'")
    if authorization.get("retention_policy") == "indefinite" and retention_until is not None:
        raise ValueError("retention_until must be omitted for indefinite retention")
    if authorization.get("retention_policy") not in {"until", "indefinite"}:
        raise ValueError("retention_policy must be 'until' or 'indefinite'")

    grant = PermissionGrant(
        grant_reference=reference,
        granted_by=granted_by,
        allowed_operations=operations,
        expires_at=expires_at,
        authorization_basis=basis,
        license_reference=license_reference,
        authorization_evidence_url=evidence_url,
        retention_until=retention_until,
    )
    published_at = _parse_datetime(source.get("published_at"), "source.published_at")
    evidence = (EvidenceReference(evidence_url, "transcript_authorization", basis.value, license_reference),)
    document = SourceDocument(
        source_type=SourceType.YOUTUBE,
        source_id=video_id,
        original_url=original_url,
        title=title,
        source_name=channel_name,
        published_at=published_at,
        language=language,
        channel_id=(str(source["channel_id"]).strip() or None) if source.get("channel_id") else None,
        channel_name=channel_name,
        status=ProcessingStatus.TRANSCRIPT_READY,
        metadata_refreshed_at=_parse_datetime(source.get("metadata_refreshed_at"), "source.metadata_refreshed_at"),
        evidence=evidence,
    )
    text = DocumentText(
        kind="transcript",
        provenance=provenance,
        text=transcript_text,
        language=language,
        segments=tuple(segments),
        grant_reference=reference,
    )
    bundle = AuthorizedTranscript(document, text, grant)
    text.require_permission(document, PermissionOperation.RETAIN, grant, now=current)
    return bundle


def load_authorized_transcript_file(path: str | Path, *, now: datetime | None = None) -> AuthorizedTranscript:
    """Read a user-provided JSON transcript file; never accesses YouTube."""

    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_authorized_transcript(value, now=now)


def prepare_transcript_analysis(bundle: AuthorizedTranscript) -> dict[str, Any]:
    """Return the existing analyzer input contract with timestamped evidence labels."""

    payload = bundle.analyzer_input()
    payload["article_text"] = "\n".join(
        f"[{segment.start_ms if segment.start_ms is not None else '?'}-"
        f"{segment.end_ms if segment.end_ms is not None else '?'} ms]"
        f"[{segment.discourse_role.value}]"
        f"[{segment.speaker_label or 'unknown speaker'}] {segment.text}"
        for segment in bundle.text.segments
    )
    payload["transcript_provenance"] = bundle.text.provenance.value
    payload["channel_id"] = bundle.document.channel_id
    return payload


def analyze_authorized_transcript(bundle: AuthorizedTranscript, *, analyzer=None) -> dict[str, Any]:
    """Run existing Gold analysis after the ANALYZE grant check; no persistence."""

    from src.llm_analyzer import analyze_single_article

    run_analyzer = analyzer or analyze_single_article
    return run_analyzer(prepare_transcript_analysis(bundle))


def persist_authorized_transcript(
    bundle: AuthorizedTranscript,
    analysis: Mapping[str, Any],
    *,
    db_config: Mapping[str, Any],
    retention_policy: str,
) -> dict[str, int]:
    """Atomically merge an authorized transcript and its Gold analysis.

    The explicit test-database guard prevents accidental use of the configured
    application database. Apply migration 004 before calling this function.
    Existing Gold article/event/issue/RAG identities are reused.
    """
    if not isinstance(db_config, Mapping) or not all(db_config.get(k) for k in ("host", "port", "dbname", "user")):
        raise ValueError("explicit host, port, dbname, and user are required")
    if "test" not in str(db_config["dbname"]).lower() and "disposable" not in str(db_config["dbname"]).lower():
        raise ValueError("transcript persistence is restricted to an explicitly named disposable/test database")
    if retention_policy not in {"until", "indefinite"}:
        raise ValueError("retention_policy must be until or indefinite")
    if (retention_policy == "until") != (bundle.grant.retention_until is not None):
        raise ValueError("retention_policy must match the authorization grant's retention_until field")
    if not bundle.grant.allows(PermissionOperation.RETAIN):
        raise PermissionError("active RETAIN permission is required")
    if not bundle.grant.allows(PermissionOperation.ANALYZE):
        raise PermissionError("active ANALYZE permission is required before persisting analysis")
    if not bundle.grant.allows(PermissionOperation.AGGREGATE):
        raise PermissionError("active AGGREGATE permission is required for shared Gold/geographic analytics")

    from src.db_loader import (
        _replace_country_impacts,
        _replace_entities,
        _replace_issues,
        _upsert_article,
        _upsert_event,
    )

    article = dict(analysis)
    article.update({
        "canonical_url": bundle.document.original_url,
        "source_name": bundle.document.channel_name or bundle.document.source_name,
        "title": bundle.document.title,
        "published_at": bundle.document.published_at,
        "language": bundle.document.language or bundle.text.language,
    })
    conn = psycopg2.connect(**dict(db_config), connect_timeout=10)
    try:
        # PostgreSQL's Windows locale can default to WIN1252; transcript text is Arabic.
        conn.set_client_encoding("UTF8")
        with conn.cursor() as cur:
            source_key = bundle.document.channel_id or (bundle.document.channel_name or bundle.document.source_name).casefold()
            cur.execute(
                """INSERT INTO content_sources (source_type, source_key, display_name)
                   VALUES ('youtube', %s, %s)
                   ON CONFLICT (source_type, source_key) DO UPDATE SET
                     display_name = COALESCE(NULLIF(BTRIM(EXCLUDED.display_name), ''), content_sources.display_name)
                   RETURNING id""",
                (source_key, bundle.document.channel_name or bundle.document.source_name),
            )
            source_id = cur.fetchone()[0]
            cur.execute(
                """INSERT INTO source_documents
                     (content_source_id, source_type, source_item_id, original_url, title, published_at,
                      language, processing_status)
                   VALUES (%s, 'youtube', %s, %s, %s, %s, %s, 'analyzed')
                   ON CONFLICT (source_type, source_item_id) DO UPDATE SET
                     original_url = EXCLUDED.original_url,
                     title = COALESCE(NULLIF(BTRIM(EXCLUDED.title), ''), source_documents.title),
                     published_at = COALESCE(EXCLUDED.published_at, source_documents.published_at),
                     language = COALESCE(NULLIF(BTRIM(EXCLUDED.language), ''), source_documents.language),
                     processing_status = 'analyzed', updated_at = NOW()
                   RETURNING id""",
                (source_id, bundle.document.source_id, bundle.document.original_url,
                 bundle.document.title, bundle.document.published_at,
                 bundle.document.language or bundle.text.language),
            )
            source_document_id = cur.fetchone()[0]
            # Import input is not an approval authority. A separate trusted
            # review workflow must create this grant before transcript import.
            cur.execute(
                """SELECT id, authorization_status, allowed_operations, revoked_at,
                          expires_at, retention_until, reviewed_by, reviewed_at,
                          granted_by, authorization_basis, license_reference,
                          authorization_evidence_url, retention_policy
                   FROM document_permissions
                   WHERE source_document_id=%s AND grant_reference=%s
                   FOR UPDATE""",
                (source_document_id, bundle.grant.grant_reference),
            )
            permission_row = cur.fetchone()
            if not permission_row:
                raise PermissionError("no pre-approved database grant exists for this source document")
            (permission_id, auth_status, stored_ops, revoked_at, expires_at, retain_until,
             reviewer, reviewed_at, granted_by, basis, license_ref, evidence_url, stored_retention) = permission_row
            if auth_status != "authorized" or revoked_at is not None:
                raise PermissionError("stored grant is revoked or not authorized; refusing to reactivate it")
            if not reviewer or not reviewed_at:
                raise PermissionError("grant must have a trusted reviewer and review timestamp")
            if (granted_by != bundle.grant.granted_by
                    or basis != bundle.grant.authorization_basis.value
                    or license_ref != bundle.grant.license_reference
                    or evidence_url != bundle.grant.authorization_evidence_url
                    or stored_retention != retention_policy
                    or expires_at != bundle.grant.expires_at
                    or retain_until != bundle.grant.retention_until):
                raise PermissionError("transcript authorization details do not match the reviewed database grant")
            if expires_at is not None and expires_at <= datetime.now(timezone.utc):
                raise PermissionError("stored authorization grant has expired")
            if retain_until is not None and retain_until <= datetime.now(timezone.utc):
                raise PermissionError("stored transcript retention period has expired")
            if not set(sorted(op.value for op in bundle.grant.allowed_operations)).issubset(set(stored_ops or [])):
                raise PermissionError("input requests operations outside the approved database grant")
            cur.execute(
                """INSERT INTO document_transcripts
                     (source_document_id, permission_id, provenance, language, transcript_sha256,
                      timestamps_available)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (source_document_id, permission_id, transcript_sha256) DO NOTHING
                   RETURNING id""",
                (source_document_id, permission_id, bundle.text.provenance.value,
                 bundle.text.language or bundle.document.language or "ar", bundle.transcript_sha256,
                 bundle.timestamps_available),
            )
            row = cur.fetchone()
            if row:
                transcript_id = row[0]
                cur.execute("UPDATE document_transcripts SET is_active=FALSE WHERE source_document_id=%s AND id<>%s", (source_document_id, transcript_id))
                cur.execute("UPDATE document_transcripts SET is_active=TRUE WHERE id=%s", (transcript_id,))
            else:
                cur.execute("SELECT id FROM document_transcripts WHERE source_document_id=%s AND permission_id=%s AND transcript_sha256=%s",
                            (source_document_id, permission_id, bundle.transcript_sha256))
                transcript_id = cur.fetchone()[0]
                cur.execute("UPDATE document_transcripts SET is_active=FALSE WHERE source_document_id=%s AND id<>%s", (source_document_id, transcript_id))
            for segment in bundle.text.segments:
                cur.execute(
                    """INSERT INTO document_transcript_segments
                         (transcript_id, sequence, start_ms, end_ms, speaker_label, discourse_role, segment_text)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (transcript_id, sequence) DO NOTHING""",
                    (transcript_id, segment.sequence, segment.start_ms, segment.end_ms,
                     segment.speaker_label, segment.discourse_role.value, segment.text),
                )
            article_id = _upsert_article(cur, article, source_document_id)
            cur.execute(
                "UPDATE article_chunks SET is_active=FALSE WHERE article_id=%s AND transcript_id IS NOT NULL AND transcript_id<>%s",
                (article_id, transcript_id),
            )
            entities = _replace_entities(cur, article_id, article.get("entities") or [])
            impacts = _replace_country_impacts(cur, article_id, article.get("country_impacts") or [])
            events, locations = _upsert_event(cur, article_id, article.get("event"))
            issues = _replace_issues(cur, article_id, article.get("issues") or [])
        conn.commit()
        return {"source_document_id": source_document_id, "transcript_id": transcript_id,
                "article_id": article_id, "entities_inserted": entities, "impacts_merged": impacts,
                "events_upserted": events, "locations_inserted": locations, "issues_inserted": issues}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
