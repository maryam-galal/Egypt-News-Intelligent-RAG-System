# Project explanation

This document explains the purpose of the project, the Egypt relevance
rules, and the answer contract.

## Purpose

Phase 1 of an Egypt-focused news RAG system. It combines:

- A PostgreSQL "Gold" archive of Egyptian newspaper articles
  (analyzed, with embeddings).
- Public Telegram channel posts, analyzed with the same Gold pipeline and
  indexed for retrieval.
- YouTube evidence: public captions, permission-free transcripts, or
  audio-derived transcripts.
- A chatbot (Arabic) that answers questions by retrieving and assessing
  evidence, with on-demand YouTube discovery when archive evidence is
  insufficient.

## Egypt relevance rules

Egypt is the collection scope. Evidence is Egypt-relevant only when it
ties to Egypt as:

1. a location (Egypt or its governorates/regions as the subject of the
   event), or
2. an Egyptian entity or institution (persons, organizations, bodies),
   or
3. an internationally significant impact of Egypt.

The system must **not** treat evidence as Egypt-relevant merely because:

- it mentions Cairo or Egypt incidentally,
- the publisher is Egyptian,
- an Egyptian person is mentioned in passing,
- it falls in an "Egypt"-related category, or
- it contains the word "Egypt"/"مصر".

This governs collection, analysis, eligibility, YouTube discovery,
retrieval, and answers.

## Retrieval requirements

- Configurable candidate pools (bounded by env settings).
- Hybrid semantic/lexical search.
- Geographic and temporal filtering (date windows, freshness).
- Duplicate/syndication handling (same story across outlets/videos is
  deduplicated or corroborated).
- Evidence sufficiency: an item is usable only if it passes quality,
  location, date, and coverage checks.

## Answer contract

Answers are in Arabic and must:

- be evidence-grounded: cite only supporting evidence (source name, title,
  date, and, for YouTube, the timestamped transcript excerpt);
- include source dates and YouTube timestamps where the evidence is timed;
- disclose disagreement, uncertainty, and missing coverage;
- abstain (state that evidence is insufficient) when the archive does not
  establish the asked facts.

Deterministic contracts handle recurring question shapes:

- identity questions (`من هي سوزي الأردنية؟` style): the answer
  discloses ambiguity rather than inventing a full biography;
- weather forecast questions: the answer reflects the available forecast
  evidence for today, and a nationwide Egyptian forecast is accepted
  even without the literal word "مصر";
- current fuel price questions: require verified pump prices for both
  fuel types;
- gold price questions: exclude hypothetical/forecast prices from the
  reported figures; the cited quote must contain the actual numbers;
- elongated/garbled queries are normalized (repeated characters are
  stripped) and answered from the same evidence.

## Acceptance questions (current replay)

The acceptance replay (`scripts/retrieval_quality_acceptance.py`) covers:

- `من هي سوزي الأردنية؟`
- `من هو حسام حسن؟`
- `أقصد كابتن حسام حسن لاعب ومدرب منتخب مصر`
- `ما توقعات الطقس في مصر اليوم؟`
- `ما آخر أخبار الصحة في مصر؟`
- `ما أسعار البنزين والسولار في مصر حاليًا؟`
- gold price injection and elongated gold query variants

Current replay results (see `RETRIEVAL_QUALITY_ACCEPTANCE_20261211.md`):
Suzy identity (1 source), Hossam (ambiguous, 1 source), sports follow-up
(1 source), weather today (sufficient, 1 source), Egypt health (7
sources), fuel current (no verified current pump-price evidence in the
archive), gold injection and elongated gold (gold contract answer with
the actual reported figures: 5,950 / 6,800 / 5,098 for carats 21/24/18).
