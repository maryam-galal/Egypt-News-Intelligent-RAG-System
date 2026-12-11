-- Durable per-conversation RAG question limits and idempotent response replay.
BEGIN;

CREATE TABLE IF NOT EXISTS public.rag_conversations (
    conversation_id UUID PRIMARY KEY,
    question_count SMALLINT NOT NULL DEFAULT 0 CHECK (question_count BETWEEN 0 AND 4),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.rag_conversation_requests (
    conversation_id UUID NOT NULL REFERENCES public.rag_conversations(conversation_id) ON DELETE CASCADE,
    request_id UUID NOT NULL,
    request_fingerprint CHAR(64) NOT NULL,
    response_payload JSONB NOT NULL,
    accepted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (conversation_id, request_id)
);

CREATE INDEX IF NOT EXISTS idx_rag_conversation_requests_accepted
    ON public.rag_conversation_requests (conversation_id, accepted_at);

COMMIT;
