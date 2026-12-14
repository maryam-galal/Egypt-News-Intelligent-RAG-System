"""Source-neutral document contracts shared by newspaper and video ingestion.

These types are deliberately independent of persistence and provider SDKs. They
do not grant permission to use content; callers must supply an active grant for
every YouTube text operation beyond metadata discovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, FrozenSet, Mapping, Protocol


class SourceType(str, Enum):
    NEWSPAPER = "newspaper"
    YOUTUBE = "youtube"
    TELEGRAM = "telegram"


class ProcessingStatus(str, Enum):
    DISCOVERED = "discovered"
    METADATA_ONLY = "metadata_only"
    TRANSCRIPT_READY = "transcript_ready"
    ANALYSIS_PENDING = "analysis_pending"
    ANALYZED = "analyzed"
    INDEXED = "indexed"
    EXCLUDED = "excluded"
    FAILED = "failed"


class TextProvenance(str, Enum):
    PUBLISHER_ARTICLE = "publisher_article"
    MODEL_GENERATED_SUMMARY = "model_generated_summary"
    CREATOR_PROVIDED_CAPTION = "creator_provided_caption"
    AUTHORIZED_YOUTUBE_CAPTION = "authorized_youtube_caption"
    LICENSED_PROVIDER_TRANSCRIPT = "licensed_provider_transcript"
    ASR_FROM_AUTHORIZED_AUDIO = "asr_from_authorized_audio"
    PUBLIC_YOUTUBE_TRANSCRIPT_UI = "public_youtube_transcript_ui"
    PUBLISHER_PUBLIC_TRANSCRIPT = "publisher_public_transcript"
    YOUTUBE_MANUAL_CAPTION = "youtube_manual_caption"
    YOUTUBE_AUTO_CAPTION = "youtube_auto_caption"
    ASR_FROM_PUBLIC_AUDIO = "asr_from_public_audio"


class PermissionOperation(str, Enum):
    RETAIN = "retain"
    TRANSCRIBE = "transcribe"
    ANALYZE = "analyze"
    EMBED = "embed"
    RETRIEVE = "retrieve"
    DISPLAY = "display"
    AGGREGATE = "aggregate"


class AuthorizationBasis(str, Enum):
    CREATOR_SUPPLIED = "creator_supplied"
    LICENSED_PROVIDER = "licensed_provider"
    OTHER_DOCUMENTED = "other_documented"


class TranscriptDiscourseRole(str, Enum):
    REPORTING = "reporting"
    INTERVIEW = "interview"
    STATEMENT = "statement"
    COMMENTARY = "commentary"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    """Source provenance used to verify identity, rights, or extracted facts."""

    source_url: str
    role: str
    source_class: str = "other"
    note: str | None = None
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.source_url.strip():
            raise ValueError("source_url must not be empty")
        if not self.role.strip():
            raise ValueError("role must not be empty")


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """Shared identity and common metadata for one source item.

    ``source_id`` is the publisher's canonical article URL for newspapers and
    Telegram posts and the stable video ID for YouTube. Database IDs are
    assigned separately.
    """

    source_type: SourceType
    source_id: str
    original_url: str
    title: str
    source_name: str
    published_at: datetime | None = None
    language: str | None = None
    channel_id: str | None = None
    channel_name: str | None = None
    status: ProcessingStatus = ProcessingStatus.DISCOVERED
    metadata_refreshed_at: datetime | None = None
    evidence: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        try:
            normalized_type = SourceType(self.source_type)
        except ValueError as exc:
            raise ValueError(f"unsupported source_type: {self.source_type!r}") from exc
        object.__setattr__(self, "source_type", normalized_type)
        for name in ("source_id", "original_url", "title", "source_name"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must not be empty")

    @property
    def document_key(self) -> str:
        """Stable source-scoped key; this is not a replacement for a DB primary key."""

        return f"{self.source_type.value}:{self.source_id}"


@dataclass(frozen=True, slots=True)
class PermissionGrant:
    """A recorded grant and its explicit allowed operations."""

    grant_reference: str
    granted_by: str
    allowed_operations: FrozenSet[PermissionOperation] = field(default_factory=frozenset)
    expires_at: datetime | None = None
    revoked_at: datetime | None = None
    authorization_basis: AuthorizationBasis | None = None
    license_reference: str | None = None
    authorization_evidence_url: str | None = None
    retention_until: datetime | None = None

    def __post_init__(self) -> None:
        if not self.grant_reference.strip() or not self.granted_by.strip():
            raise ValueError("grant_reference and granted_by must not be empty")
        try:
            operations = frozenset(PermissionOperation(op) for op in self.allowed_operations)
        except ValueError as exc:
            raise ValueError("allowed_operations contains an unsupported operation") from exc
        object.__setattr__(self, "allowed_operations", operations)
        if self.authorization_basis is not None:
            try:
                object.__setattr__(self, "authorization_basis", AuthorizationBasis(self.authorization_basis))
            except ValueError as exc:
                raise ValueError("unsupported authorization basis") from exc
        for name in ("expires_at", "revoked_at", "retention_until"):
            value = getattr(self, name)
            if value is not None and value.tzinfo is None:
                raise ValueError(f"{name} must be timezone-aware")

    def allows(
        self,
        operation: PermissionOperation,
        *,
        now: datetime | None = None,
    ) -> bool:
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        if self.revoked_at is not None:
            if self.revoked_at.tzinfo is None:
                raise ValueError("revoked_at must be timezone-aware")
            if self.revoked_at <= current:
                return False
        if self.expires_at is not None:
            if self.expires_at.tzinfo is None:
                raise ValueError("expires_at must be timezone-aware")
            if self.expires_at <= current:
                return False
        if self.retention_until is not None and self.retention_until <= current:
            return False
        return operation in self.allowed_operations


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    """Transcript evidence unit; offsets may be absent for untimed provider text.

    Timed segments keep offsets measured from video start. Untimed segments have
    both offsets set to None; the importer must not invent a timecode.
    """

    sequence: int
    start_ms: int | None
    end_ms: int | None
    text: str
    speaker_label: str | None = None
    discourse_role: TranscriptDiscourseRole = TranscriptDiscourseRole.UNKNOWN

    def __post_init__(self) -> None:
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")
        if self.start_ms is None and self.end_ms is not None:
            raise ValueError("end_ms cannot be set without start_ms")
        if self.start_ms is not None and (
            self.start_ms < 0 or (self.end_ms is not None and self.end_ms < self.start_ms)
        ):
            raise ValueError("segment timestamps must be ordered and non-negative")
        if not self.text.strip():
            raise ValueError("segment text must not be empty")
        try:
            object.__setattr__(self, "discourse_role", TranscriptDiscourseRole(self.discourse_role))
        except ValueError as exc:
            raise ValueError("unsupported transcript discourse role") from exc


@dataclass(frozen=True, slots=True)
class DocumentText:
    """Text with explicit origin; article summaries remain separate fields."""

    kind: str
    provenance: TextProvenance
    text: str
    language: str | None = None
    segments: tuple[TranscriptSegment, ...] = ()
    grant_reference: str | None = None

    def __post_init__(self) -> None:
        try:
            normalized_provenance = TextProvenance(self.provenance)
        except ValueError as exc:
            raise ValueError(f"unsupported text provenance: {self.provenance!r}") from exc
        object.__setattr__(self, "provenance", normalized_provenance)
        if self.kind not in {"article_text", "transcript", "summary"}:
            raise ValueError("kind must be article_text, transcript, or summary")
        if not self.text.strip():
            raise ValueError("document text must not be empty")
        if self.kind == "transcript" and self.provenance is TextProvenance.PUBLISHER_ARTICLE:
            raise ValueError("publisher article provenance cannot identify a transcript")

    @property
    def timestamps_available(self) -> bool:
        """True only when every transcript segment carries a start offset."""
        return bool(self.segments) and all(segment.start_ms is not None for segment in self.segments)

    def is_usable_for(
        self,
        document: SourceDocument,
        operation: PermissionOperation,
        grant: PermissionGrant | None,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Fail closed for YouTube; public text types need no grant."""

        if document.source_type in (SourceType.NEWSPAPER, SourceType.TELEGRAM):
            if self.kind == "article_text":
                return operation in {
                    PermissionOperation.ANALYZE,
                    PermissionOperation.RETAIN,
                    PermissionOperation.EMBED,
                    PermissionOperation.RETRIEVE,
                    PermissionOperation.DISPLAY,
                }
            if self.kind == "summary":
                return operation in {
                    PermissionOperation.RETAIN,
                    PermissionOperation.EMBED,
                    PermissionOperation.RETRIEVE,
                    PermissionOperation.DISPLAY,
                }
            return False
        if operation is PermissionOperation.ANALYZE and self.kind == "summary":
            return False
        if grant is None or not self.grant_reference:
            return False
        if self.grant_reference != grant.grant_reference:
            return False
        return grant.allows(operation, now=now)

    def require_permission(
        self,
        document: SourceDocument,
        operation: PermissionOperation,
        grant: PermissionGrant | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        """Raise instead of allowing an unauthorized operation to continue."""

        if not self.is_usable_for(document, operation, grant, now=now):
            raise PermissionError(
                f"{operation.value} is not authorized for {document.source_type.value} document"
            )


class SourceAcquirer(Protocol):
    """Source-specific acquisition boundary; no provider client is supplied here."""

    source_type: SourceType

    def discover(self, **criteria: Any) -> list[SourceDocument]: ...

    def obtain_text(self, document: SourceDocument) -> DocumentText | None: ...


class DocumentAnalyzer(Protocol):
    """Shared analysis interface for permitted source text."""

    def __call__(
        self,
        document: SourceDocument,
        text: DocumentText,
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    """A source-neutral retrieval hit used by the single chat/RAG layer."""

    document: SourceDocument
    score: float
    text: DocumentText | None = None


@dataclass(frozen=True, slots=True)
class DocumentCitation:
    """Citation fields that preserve each source's original URL."""

    source_type: SourceType
    source_id: str
    source_name: str
    title: str
    original_url: str
    published_at: datetime | None


class DocumentRetriever(Protocol):
    """One retrieval boundary that can later accept multiple source adapters."""

    def retrieve(
        self,
        query: str,
        *,
        source_types: tuple[SourceType, ...] | None = None,
        limit: int = 5,
    ) -> list[RetrievedDocument]: ...


def citation_for(document: SourceDocument) -> DocumentCitation:
    """Build source-specific citation metadata without rewriting its URL."""

    return DocumentCitation(
        source_type=document.source_type,
        source_id=document.source_id,
        source_name=document.source_name,
        title=document.title,
        original_url=document.original_url,
        published_at=document.published_at,
    )


def analyze_permitted_document(
    document: SourceDocument,
    text: DocumentText,
    analyzer: DocumentAnalyzer,
    *,
    grant: PermissionGrant | None = None,
    now: datetime | None = None,
) -> Mapping[str, Any]:
    """Run the shared analyzer contract only after the per-operation gate."""

    text.require_permission(document, PermissionOperation.ANALYZE, grant, now=now)
    return analyzer(document, text)


def to_legacy_article_input(
    document: SourceDocument,
    text: DocumentText,
    *,
    grant: PermissionGrant | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Adapt an authorized document to the existing analyzer's input contract.

    This is an interface only: it performs no acquisition, model call, database
    write, transcript operation, or YouTube API request.
    """

    if document.source_type in (SourceType.NEWSPAPER, SourceType.TELEGRAM) and text.kind != "article_text":
        raise ValueError("The public-text analyzer requires article_text, not a summary")
    text.require_permission(document, PermissionOperation.ANALYZE, grant, now=now)
    if text.kind not in {"article_text", "transcript"}:
        raise ValueError("The analyzer requires source article text or an authorized transcript, not a summary")
    return {
        "canonical_url": document.original_url,
        "source_name": document.source_name,
        "title": document.title,
        "published_at": document.published_at.isoformat() if document.published_at else "",
        "language": text.language or document.language or "",
        "article_text": text.text,
        "source_type": document.source_type.value,
        "source_id": document.source_id,
        "evidence": [
            {
                "source_url": evidence.source_url,
                "role": evidence.role,
                "source_class": evidence.source_class,
                "note": evidence.note,
            }
            for evidence in document.evidence
        ],
    }
