-- Add stable identities for future LLM failure imports without rewriting history.
-- Existing rows remain present with a NULL failure_key; only newly imported rows
-- receive a deterministic key and are protected against concurrent duplicates.
BEGIN;

ALTER TABLE public.llm_failures
    ADD COLUMN IF NOT EXISTS failure_key TEXT;

CREATE UNIQUE INDEX IF NOT EXISTS idx_llm_failures_failure_key
    ON public.llm_failures (failure_key)
    WHERE failure_key IS NOT NULL;

COMMIT;
