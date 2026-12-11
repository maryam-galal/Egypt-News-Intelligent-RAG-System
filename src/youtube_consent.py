"""Consent-gated on-demand YouTube discovery.

Retrieval always runs first. When the evidence is insufficient, the RAG engine
creates a persisted approval request and returns it to the caller. No YouTube
API search, transcript download, or audio transcription happens until the user
explicitly approves the request and the backend has atomically transitioned the
row to ``approved``. A decline transitions the row to ``declined`` and stops.

The approval row also acts as the durable job record polled by the frontend.
"""
from __future__ import annotations

import hashlib
import json
import logging
import secrets
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from src.db_loader import get_db_config
from src.date_window import DateWindow
from src.youtube_auto_config import AutoCollectionConfig
from src.youtube_keywords import ensure_auto_schema

logger = logging.getLogger("egypt_news.youtube_consent")

PENDING = "pending"
APPROVED = "approved"
PROCESSING = "processing"
COMPLETED = "completed"
DECLINED = "declined"
FAILED = "failed"
EXPIRED = "expired"

# The persisted status values above are retained for backward compatibility
# with existing rows, API clients, and the frontend.  They are mapped to the
# single canonical consent state machine below.  ``declined`` is the persisted
# spelling of the user-visible ``cancelled`` state; ``processing`` is
# ``running``.  No second state store is introduced.
CANONICAL_STATES: dict[str, str] = {
    PENDING: "pending_approval",
    APPROVED: "approved",
    PROCESSING: "running",
    COMPLETED: "completed",
    DECLINED: "cancelled",
    FAILED: "failed",
    EXPIRED: "expired",
}

# Only these transitions are legal.  Every write path checks it either with an
# atomic ``WHERE status=...`` guard or through ``can_transition``.
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    PENDING: frozenset({APPROVED, DECLINED, EXPIRED}),
    APPROVED: frozenset({PROCESSING}),
    PROCESSING: frozenset({COMPLETED, FAILED}),
    COMPLETED: frozenset(),
    DECLINED: frozenset(),
    FAILED: frozenset(),
    EXPIRED: frozenset(),
}

TERMINAL_STATES = frozenset({COMPLETED, DECLINED, FAILED, EXPIRED})


def canonical_state(status: str | None) -> str:
    """Return the public canonical state for a persisted status value."""
    return CANONICAL_STATES.get(str(status or ""), "unknown")


def can_transition(current: str | None, target: str | None) -> bool:
    """Validate a consent state transition (``False`` for unknown states)."""
    return str(target or "") in ALLOWED_TRANSITIONS.get(str(current or ""), frozenset())


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _connect(db_config: Mapping[str, Any] | None = None):
    conn = psycopg2.connect(
        **dict(db_config or get_db_config()), cursor_factory=RealDictCursor, connect_timeout=10
    )
    conn.set_client_encoding("UTF8")
    return conn


def _hash_token(token: str) -> str:
    return hashlib.sha256(str(token or "").encode("utf-8")).hexdigest()


def _parse_uuid(value: Any) -> str | None:
    if value is None or value == "":
        return None
    try:
        return str(uuid.UUID(str(value)))
    except (TypeError, ValueError, AttributeError):
        return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def ensure_consent_schema(db_config: Mapping[str, Any] | None = None) -> None:
    ensure_auto_schema(db_config)


def create_approval(
    *,
    question: str,
    conversation_id: Any = None,
    request_id: Any = None,
    governorate: str | None = None,
    category: str | None = None,
    days: int | None = None,
    top_k: int = 5,
    source_types: Sequence[str] | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
    date_window: DateWindow | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist a pending approval and return the one-time token."""
    config = config or AutoCollectionConfig.from_env()
    ensure_consent_schema(db_config)
    token = secrets.token_urlsafe(32)
    token_hash = _hash_token(token)
    request_uuid = _parse_uuid(request_id)
    conversation_uuid = _parse_uuid(conversation_id)
    expires_at = _now() + timedelta(minutes=max(1, config.approval_ttl_minutes))
    source_list = list(source_types) if source_types else None
    window_payload = (
        date_window.as_dict()
        if isinstance(date_window, DateWindow)
        else _jsonable(dict(date_window)) if date_window else None
    )
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            existing = None
            if request_uuid:
                cur.execute(
                    """UPDATE rag_discovery_approvals SET
                         status='expired', updated_at=NOW()
                       WHERE request_id=%s AND status='pending' AND expires_at <= NOW()""",
                    (request_uuid,),
                )
                cur.execute(
                    """SELECT id FROM rag_discovery_approvals
                       WHERE request_id=%s AND status='pending' AND expires_at > NOW()
                       ORDER BY id DESC LIMIT 1""",
                    (request_uuid,),
                )
                existing = cur.fetchone()
            if existing:
                cur.execute(
                    """UPDATE rag_discovery_approvals SET
                         token_hash=%s,
                         conversation_id=COALESCE(%s, conversation_id),
                         question=%s,
                         governorate=%s,
                         category=%s,
                         days=%s,
                         top_k=%s,
                         source_types=%s,
                         history=%s,
                         date_window=%s,
                         expires_at=%s,
                         updated_at=NOW()
                       WHERE id=%s""",
                    (
                        token_hash, conversation_uuid, question, governorate, category,
                        days, max(1, int(top_k)), source_list,
                        Json(_jsonable(list(history or []))),
                        Json(window_payload) if window_payload else None,
                        expires_at, existing["id"],
                    ),
                )
                approval_id = int(existing["id"])
            else:
                cur.execute(
                    """INSERT INTO rag_discovery_approvals
                         (token_hash, request_id, conversation_id, question, governorate,
                          category, days, top_k, source_types, history, date_window, status,
                          expires_at, updated_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending',%s,NOW())
                       RETURNING id""",
                    (
                        token_hash, request_uuid, conversation_uuid, question, governorate,
                        category, days, max(1, int(top_k)), source_list,
                        Json(_jsonable(list(history or []))),
                        Json(window_payload) if window_payload else None,
                        expires_at,
                    ),
                )
                approval_id = int(cur.fetchone()["id"])
        conn.commit()
    return {
        "token": token,
        "id": approval_id,
        "request_id": request_uuid,
        "conversation_id": conversation_uuid,
        "question": question,
        "status": PENDING,
        "expires_at": expires_at.isoformat(),
        "approval_required": True,
        "message": (
            "لا توجد أدلة كافية في الأرشيف الحالي. قد يتطلب البحث الإضافي وقتًا أطول "
            "لجمع المواد واستخراج النصوص وفهرستها قبل الإجابة. هل تسمح بالبحث في المصادر "
            "الصحفية ويوتيوب عن مواد مرتبطة بالسؤال، أم تفضّل الإلغاء؟ لن يبدأ أي بحث أو "
            "تنزيل قبل موافقتك."
        ),
    }


def _public(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    status = str(row.get("status") or "")
    approval_id = row.get("id")
    return {
        "id": approval_id,
        # A stable, unique identifier for this discovery operation.  It is
        # derived from the durable approval row, so every API response and
        # every poll refers to exactly one operation.
        "operation_id": f"discovery-{approval_id}" if approval_id is not None else None,
        "request_id": _jsonable(row.get("request_id")),
        "conversation_id": _jsonable(row.get("conversation_id")),
        "question": row.get("question"),
        "governorate": row.get("governorate"),
        "category": row.get("category"),
        "days": row.get("days"),
        "top_k": row.get("top_k"),
        "source_types": _jsonable(row.get("source_types")),
        "date_window": _jsonable(row.get("date_window")),
        "status": status,
        # Canonical state-machine value: pending_approval/approved/running/
        # completed/cancelled/failed/expired.
        "state": canonical_state(status),
        "terminal": status in TERMINAL_STATES,
        "created_at": _jsonable(row.get("created_at")),
        "updated_at": _jsonable(row.get("updated_at")),
        "expires_at": _jsonable(row.get("expires_at")),
        "decided_at": _jsonable(row.get("decided_at")),
        "completed_at": _jsonable(row.get("completed_at")),
        "error": row.get("error"),
        "response": _jsonable(row.get("response")),
        "approval_required": status == PENDING,
    }


def get_approval(
    token: str, *, db_config: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    if not token:
        return None
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM rag_discovery_approvals WHERE token_hash=%s",
                (_hash_token(token),),
            )
            row = cur.fetchone()
    return _public(row)


def _approve_with_transition(
    token: str, *, db_config: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any] | None, bool]:
    """Atomically move a pending approval to approved, returning (row, transitioned)."""
    if not token:
        return None, False
    token_hash = _hash_token(token)
    transitioned = False
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE rag_discovery_approvals SET
                     status='approved', decided_at=NOW(), updated_at=NOW()
                   WHERE token_hash=%s AND status='pending' AND expires_at > NOW()
                   RETURNING *""",
                (token_hash,),
            )
            row = cur.fetchone()
            if row is not None:
                transitioned = True
            else:
                cur.execute(
                    """UPDATE rag_discovery_approvals SET
                         status='expired', updated_at=NOW()
                       WHERE token_hash=%s AND status='pending' AND expires_at <= NOW()""",
                    (token_hash,),
                )
                cur.execute(
                    "SELECT * FROM rag_discovery_approvals WHERE token_hash=%s",
                    (token_hash,),
                )
                row = cur.fetchone()
        conn.commit()
    return _public(row), transitioned


def approve(
    token: str, *, db_config: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Atomically move a pending approval to approved. No discovery happens here."""
    approval, _ = _approve_with_transition(token, db_config=db_config)
    return approval


def _approve_and_claim(
    token: str, *, db_config: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any] | None, bool, bool]:
    """Atomically approve and claim the operation for exactly one worker.

    ``pending -> approved -> processing`` happens in one transaction.  This
    removes the crash window in which a row could be approved but no worker
    had been started.  Returns ``(row, transitioned, claimed)``.
    """
    if not token:
        return None, False, False
    token_hash = _hash_token(token)
    transitioned = False
    claimed = False
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE rag_discovery_approvals SET
                     status='approved', decided_at=NOW(), updated_at=NOW()
                   WHERE token_hash=%s AND status='pending' AND expires_at > NOW()
                   RETURNING *""",
                (token_hash,),
            )
            row = cur.fetchone()
            if row is not None:
                transitioned = True
                cur.execute(
                    """UPDATE rag_discovery_approvals SET
                         status='processing', updated_at=NOW()
                       WHERE id=%s AND status='approved'
                       RETURNING *""",
                    (row["id"],),
                )
                claimed_row = cur.fetchone()
                claimed = claimed_row is not None
                if claimed_row is not None:
                    row = claimed_row
            else:
                cur.execute(
                    """UPDATE rag_discovery_approvals SET
                         status='expired', updated_at=NOW()
                       WHERE token_hash=%s AND status='pending' AND expires_at <= NOW()""",
                    (token_hash,),
                )
                cur.execute(
                    "SELECT * FROM rag_discovery_approvals WHERE token_hash=%s",
                    (token_hash,),
                )
                row = cur.fetchone()
        conn.commit()
    return _public(row), transitioned, claimed


def _spawn_discovery_worker(
    approval_id: int,
    *,
    db_config: Mapping[str, Any] | None = None,
    already_claimed: bool,
) -> bool:
    """Start the single background worker for an already-claimed operation."""
    thread = threading.Thread(
        target=run_approved_discovery,
        kwargs={
            "approval_id": int(approval_id),
            "db_config": db_config,
            "already_claimed": already_claimed,
        },
        daemon=True,
        name=f"youtube-approval-{approval_id}",
    )
    try:
        thread.start()
        return True
    except Exception:
        logger.exception(
            "Could not start discovery worker for approval_id=%s", approval_id
        )
        if already_claimed:
            # Return the row to approved so a later, idempotent approval call
            # can retry.  This never executes discovery itself.
            with _connect(db_config) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """UPDATE rag_discovery_approvals SET
                             status='approved', updated_at=NOW()
                           WHERE id=%s AND status='processing'""",
                        (int(approval_id),),
                    )
                conn.commit()
        return False


def decline(
    token: str, *, db_config: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Atomically decline a pending approval; discovery never starts."""
    if not token:
        return None
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE rag_discovery_approvals SET
                     status='declined', decided_at=NOW(), updated_at=NOW()
                   WHERE token_hash=%s AND status='pending'
                   RETURNING *""",
                (_hash_token(token),),
            )
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    "SELECT * FROM rag_discovery_approvals WHERE token_hash=%s",
                    (_hash_token(token),),
                )
                row = cur.fetchone()
        conn.commit()
    return _public(row)


def _mark_processing(approval_id: int, db_config: Mapping[str, Any] | None = None) -> bool:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE rag_discovery_approvals SET
                     status='processing', updated_at=NOW()
                   WHERE id=%s AND status='approved'
                   RETURNING id""",
                (approval_id,),
            )
            claimed = cur.fetchone() is not None
        conn.commit()
    return claimed


def _complete(
    approval_id: int,
    response: Mapping[str, Any],
    *,
    db_config: Mapping[str, Any] | None = None,
) -> bool:
    """Move a *running* operation to completed.

    The ``status='processing'`` predicate is an atomic transition guard.  A
    late, duplicate, cancelled, failed, or already-completed worker can never
    overwrite a terminal row or turn a pending row into a completed one.
    """
    payload = json.loads(json.dumps(_jsonable(dict(response)), ensure_ascii=False, default=str))
    has_sources = bool(payload.get("sources"))
    insufficient = bool(payload.get("insufficient_evidence")) or not has_sources
    payload["evidence_found"] = has_sources and not bool(payload.get("insufficient_evidence"))
    payload["insufficient_evidence"] = insufficient
    # A completed post-discovery job must never re-emit a pending approval card.
    if isinstance(payload.get("discovery"), dict):
        payload["discovery"].pop("approval", None)
    payload.pop("approval", None)
    payload["approval_required"] = False
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE rag_discovery_approvals SET
                     status='completed', response=%s, completed_at=NOW(),
                     error=NULL, updated_at=NOW()
                   WHERE id=%s AND status='processing'
                   RETURNING id""",
                (Json(payload), approval_id),
            )
            updated = cur.fetchone() is not None
        conn.commit()
    if not updated:
        logger.warning(
            "Ignored completion for approval_id=%s: operation is no longer running",
            approval_id,
        )
    return updated


def _fail(
    approval_id: int,
    error: str,
    *,
    db_config: Mapping[str, Any] | None = None,
) -> bool:
    """Move a *running* operation to failed; never overwrite a terminal row."""
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE rag_discovery_approvals SET
                     status='failed', error=%s, completed_at=NOW(), updated_at=NOW()
                   WHERE id=%s AND status='processing'
                   RETURNING id""",
                (str(error)[:2000], approval_id),
            )
            updated = cur.fetchone() is not None
        conn.commit()
    if not updated:
        logger.warning(
            "Ignored failure for approval_id=%s: operation is no longer running",
            approval_id,
        )
    return updated


def _load_row(approval_id: int, db_config: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM rag_discovery_approvals WHERE id=%s", (approval_id,))
            row = cur.fetchone()
    return dict(row) if row else None


def run_approved_discovery(
    approval_id: int,
    *,
    db_config: Mapping[str, Any] | None = None,
    already_claimed: bool = False,
) -> dict[str, Any] | None:
    """Execute the approved job: retrieval first, then bounded discovery.

    The RAG engine is called with ``discovery_approved=True`` so it performs
    retrieval, bounded discovery, a second retrieval pass, and an evidence-based
    answer with real timestamps. It never creates a second approval request.

    ``already_claimed`` is used by the background worker path, where the
    ``processing`` claim was committed atomically with the approval.  Direct
    callers may pass an ``approved`` row; exactly one caller wins the atomic
    claim and all others return the current state without executing.
    """
    row = _load_row(approval_id, db_config)
    if row is None:
        return None
    status = str(row.get("status"))
    if already_claimed:
        if status != PROCESSING:
            return _public(row)
    else:
        if status != APPROVED:
            return _public(row)
        if not _mark_processing(approval_id, db_config):
            return _public(_load_row(approval_id, db_config))
    try:
        from src.rag_engine import answer_question_with_rag
        from src.newspaper_on_demand_discovery import NewspaperDiscoveryConfig

        source_types = row.get("source_types")
        stored_window = row.get("date_window")
        date_window = DateWindow.from_dict(stored_window) if stored_window else None
        allow_newspaper = NewspaperDiscoveryConfig.from_env().enabled and (
            source_types is None or "newspaper" in source_types
        )
        result = answer_question_with_rag(
            question=str(row.get("question") or ""),
            governorate=row.get("governorate"),
            category=row.get("category"),
            days=row.get("days"),
            top_k=int(row.get("top_k") or 5),
            history=row.get("history") or None,
            source_types=tuple(source_types) if source_types else None,
            discovery_approved=True,
            newspaper_discovery=allow_newspaper,
            request_id=str(row.get("request_id")) if row.get("request_id") else None,
            trace_id=str(row.get("request_id")) if row.get("request_id") else None,
            date_window=date_window,
        )
        _complete(approval_id, result, db_config=db_config)
        return _public(_load_row(approval_id, db_config))
    except Exception as exc:
        logger.exception("Approved YouTube discovery failed for approval_id=%s", approval_id)
        _fail(approval_id, f"{type(exc).__name__}: {exc}", db_config=db_config)
        return _public(_load_row(approval_id, db_config))


def start_approval(
    token: str, *, db_config: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Approve and start the background job exactly once (idempotent).

    A repeated call for a running, completed, failed, declined, or expired
    operation returns the authoritative persisted state.  It never starts a
    second worker.  A legacy row left in ``approved`` (for example an older
    process crashed before spawning) is claimed atomically and recovered.
    """
    approval, _transitioned, claimed = _approve_and_claim(token, db_config=db_config)
    if approval is None:
        return None
    approval_id = int(approval["id"])
    if claimed:
        if not _spawn_discovery_worker(
            approval_id, db_config=db_config, already_claimed=True
        ):
            approval = _public(_load_row(approval_id, db_config)) or approval
        approval["approval_required"] = False
    elif str(approval.get("status")) == APPROVED:
        # Backward-compatible recovery for rows approved by an older build or
        # left behind before a worker was spawned.  The atomic claim ensures
        # only one caller can execute.
        if _mark_processing(approval_id, db_config):
            if _spawn_discovery_worker(
                approval_id, db_config=db_config, already_claimed=True
            ):
                approval = _public(_load_row(approval_id, db_config)) or approval
        else:
            approval = _public(_load_row(approval_id, db_config)) or approval
        approval["approval_required"] = False
    return approval


def approval_status(
    token: str, *, db_config: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    return get_approval(token, db_config=db_config)


__all__ = [
    "ALLOWED_TRANSITIONS",
    "APPROVED",
    "CANONICAL_STATES",
    "COMPLETED",
    "DECLINED",
    "EXPIRED",
    "FAILED",
    "PENDING",
    "PROCESSING",
    "TERMINAL_STATES",
    "approval_status",
    "approve",
    "can_transition",
    "canonical_state",
    "create_approval",
    "decline",
    "ensure_consent_schema",
    "get_approval",
    "run_approved_discovery",
    "start_approval",
]
