"""Durable, transaction-safe storage for RAG conversation question limits."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Callable


MAX_QUESTIONS_PER_CONVERSATION = 4


class ConversationNotFound(Exception):
    pass


class ConversationLimitReached(Exception):
    def __init__(self, conversation_id: uuid.UUID, question_count: int) -> None:
        self.conversation_id = conversation_id
        self.question_count = question_count


class IdempotencyConflict(Exception):
    pass


@dataclass
class QuestionLease:
    connection: Any
    conversation_id: uuid.UUID
    request_id: uuid.UUID
    fingerprint: str
    question_count: int


@dataclass
class QuestionStart:
    lease: QuestionLease | None
    cached_response: dict[str, Any] | None = None


def conversation_state(conversation_id: uuid.UUID, question_count: int) -> dict[str, Any]:
    return {
        "conversation_id": str(conversation_id),
        "question_count": question_count,
        "remaining_questions": max(0, MAX_QUESTIONS_PER_CONVERSATION - question_count),
        "question_limit": MAX_QUESTIONS_PER_CONVERSATION,
    }


def create_conversation(connection_factory: Callable[[], Any]) -> dict[str, Any]:
    conversation_id = uuid.uuid4()
    conn = connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO public.rag_conversations (conversation_id) VALUES (%s)",
                (str(conversation_id),),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return conversation_state(conversation_id, 0)


def get_conversation(connection_factory: Callable[[], Any], conversation_id: uuid.UUID) -> dict[str, Any] | None:
    conn = connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT question_count FROM public.rag_conversations WHERE conversation_id = %s",
                (str(conversation_id),),
            )
            row = cur.fetchone()
        if row is None:
            return None
        count = row["question_count"] if isinstance(row, dict) else row[0]
        return conversation_state(conversation_id, int(count))
    finally:
        conn.close()


def start_question(
    connection_factory: Callable[[], Any],
    conversation_id: uuid.UUID,
    request_id: uuid.UUID,
    fingerprint: str,
) -> QuestionStart:
    """Lock the conversation until finish/abort, serializing concurrent questions."""
    conn = connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT question_count
                   FROM public.rag_conversations
                   WHERE conversation_id = %s
                   FOR UPDATE""",
                (str(conversation_id),),
            )
            row = cur.fetchone()
            if row is None:
                raise ConversationNotFound
            question_count = int(row["question_count"] if isinstance(row, dict) else row[0])

            cur.execute(
                """SELECT request_fingerprint, response_payload
                   FROM public.rag_conversation_requests
                   WHERE conversation_id = %s AND request_id = %s""",
                (str(conversation_id), str(request_id)),
            )
            prior = cur.fetchone()
            if prior is not None:
                prior_fingerprint = prior["request_fingerprint"] if isinstance(prior, dict) else prior[0]
                response = prior["response_payload"] if isinstance(prior, dict) else prior[1]
                conn.commit()
                conn.close()
                # ``request_fingerprint`` is a fixed-width CHAR(64) column, so
                # PostgreSQL blank-pads shorter values.  Compare trimmed values
                # instead of treating padding as a different question.
                if str(prior_fingerprint or "").strip() != str(fingerprint or "").strip():
                    raise IdempotencyConflict
                replay = dict(response)
                replay.update(conversation_state(conversation_id, question_count))
                return QuestionStart(lease=None, cached_response=replay)

            if question_count >= MAX_QUESTIONS_PER_CONVERSATION:
                raise ConversationLimitReached(conversation_id, question_count)
        return QuestionStart(
            lease=QuestionLease(conn, conversation_id, request_id, fingerprint, question_count)
        )
    except Exception:
        if not getattr(conn, "closed", False):
            conn.rollback()
            conn.close()
        raise


def complete_question(lease: QuestionLease, response: dict[str, Any]) -> dict[str, Any]:
    """Persist the accepted answer and increment once, atomically."""
    count = lease.question_count + 1
    complete_response = {**response, **conversation_state(lease.conversation_id, count)}
    try:
        with lease.connection.cursor() as cur:
            cur.execute(
                """INSERT INTO public.rag_conversation_requests
                       (conversation_id, request_id, request_fingerprint, response_payload)
                   VALUES (%s, %s, %s, %s::jsonb)""",
                (
                    str(lease.conversation_id),
                    str(lease.request_id),
                    lease.fingerprint,
                    json.dumps(complete_response, ensure_ascii=False, default=str),
                ),
            )
            cur.execute(
                """UPDATE public.rag_conversations
                   SET question_count = %s, updated_at = NOW()
                   WHERE conversation_id = %s""",
                (count, str(lease.conversation_id)),
            )
        lease.connection.commit()
        return complete_response
    except Exception:
        lease.connection.rollback()
        raise
    finally:
        lease.connection.close()


def abort_question(lease: QuestionLease) -> None:
    try:
        lease.connection.rollback()
    finally:
        lease.connection.close()
