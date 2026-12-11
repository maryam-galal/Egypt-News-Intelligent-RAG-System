"""Deterministic Phase 2 registry seed built from the independent research CSV.

The seed is intentionally conservative:

* Research worksheet ratings remain provisional and are labelled as such.
* A channel is counted as identity-verified only when a publisher-controlled
  page exposed the exact channel ID or a publisher-controlled YouTube URL.
* Two research rows are not channels (Alexandria / Upper Egypt coverage leads)
  and two rows are explicitly out of scope on current evidence (Alhurra and the
  historic Al Jazeera Mubasher Misr listing); they are stored as excluded.
* No transcript reuse grant is invented. The only policy written by this module
  is a clearly labelled synthetic fixture for the existing Phase 1 demo video,
  and the module refuses to run against a non-test database.

Run only against the demo database, for example:

    $env:GOLD_DB_NAME = "egypt_news_youtube_demo_test"
    python -m src.youtube_registry_seed --database egypt_news_youtube_demo_test
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from src.db_loader import get_db_config
from src.youtube_channel_scoring import (
    CRITERION_LABELS,
    CRITERION_WEIGHTS,
    ChannelProfile,
    ChannelScore,
    CriterionEvidence,
    score_channel,
)
from src.youtube_registry_store import phase2_schema_ready

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_CSV = PROJECT_ROOT / "research" / "youtube_channel_scope" / "candidate_inventory.csv"
DEMO_DATABASE_SUFFIXES = ("_test", "_demo", "_sandbox")
SYNTHETIC_POLICY_REFERENCE = "DEMO-SYNTHETIC-ONLY-20261201"


@dataclass(frozen=True, slots=True)
class VerificationOverride:
    channel_id: str = ""
    official_url: str = ""
    tier: str = "research_only"
    status: str = "needs_review"
    ownership: str = ""
    evidence_url: str = ""
    note: str = ""
    excluded_reason: str = ""
    use_research_channel_id: bool = True


@dataclass(frozen=True, slots=True)
class SeedCandidate:
    profile: ChannelProfile
    research_row: Mapping[str, str]
    override: VerificationOverride
    source_rank: int


# ---------------------------------------------------------------------------
# Publisher-controlled identity evidence collected on 2026-12-01.
# Only official publisher pages are used here. YouTube pages are not used as
# proof of ownership; they are recorded only as the resulting channel target.
# ---------------------------------------------------------------------------
_EXACT_IDENTITY = {
    "Al Shorouk": VerificationOverride(
        channel_id="UCGONWo6kCXGwtyA8SHrHIAw",
        official_url="https://www.youtube.com/channel/UCGONWo6kCXGwtyA8SHrHIAw",
        tier="channel_id_verified",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.shorouknews.com/",
        note="Official Al Shorouk homepage links this exact YouTube channel ID (checked 2026-12-01).",
    ),
    "Masrawy": VerificationOverride(
        channel_id="UCpfZqY4SGVhHxF8x4XMWNew",
        official_url="https://www.youtube.com/channel/UCpfZqY4SGVhHxF8x4XMWNew",
        tier="channel_id_verified",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.masrawy.com/",
        note="Official Masrawy homepage links this exact YouTube channel ID (checked 2026-12-01).",
    ),
    "Al Araby": VerificationOverride(
        channel_id="UC65i3Fyq91uiUkIS0i5GLNQ",
        official_url="https://www.youtube.com/channel/UC65i3Fyq91uiUkIS0i5GLNQ",
        tier="channel_id_verified",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.alaraby.com/",
        note="Official Al Araby homepage links this exact YouTube channel ID (checked 2026-12-01).",
    ),
    "Cairo 24": VerificationOverride(
        channel_id="UCe4kZbXDz3DCbszW1rY5iUw",
        official_url="https://www.youtube.com/channel/UCe4kZbXDz3DCbszW1rY5iUw",
        tier="channel_id_verified",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.cairo24.com/",
        note="Official Cairo24 homepage links this exact YouTube channel ID (checked 2026-12-01).",
    ),
    "Al Bawaba News": VerificationOverride(
        channel_id="UCU0s_Dr2oPn6TGz25cj205w",
        official_url="https://www.youtube.com/channel/UCU0s_Dr2oPn6TGz25cj205w",
        tier="channel_id_verified",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.albawabhnews.com/",
        note="Official Al Bawaba homepage links this exact YouTube channel ID (checked 2026-12-01).",
    ),
    "Al Mashhad": VerificationOverride(
        channel_id="UCWnBTuzUUDpKhJPGuDQMynA",
        official_url="https://www.youtube.com/channel/UCWnBTuzUUDpKhJPGuDQMynA",
        tier="channel_id_verified",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.almashhad.com/",
        note="Official Al Mashhad homepage links this exact channel ID and the @almashhadmedia handle (checked 2026-12-01).",
    ),
    "Al Ahram": VerificationOverride(
        channel_id="UCIqfXUG5dbM8iGINnqsdriQ",
        official_url="https://www.youtube.com/channel/UCIqfXUG5dbM8iGINnqsdriQ",
        tier="channel_id_verified",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.ahram.org.eg/",
        note=(
            "Official Al-Ahram homepage links UCIqfXUG5dbM8iGINnqsdriQ. The research CSV "
            "listed UCqhZydcSkX5UGx1-zNwhGjw; that candidate is not used because the "
            "publisher-controlled page points to a different ID."
        ),
    ),
    "Al Masry Al Youm": VerificationOverride(
        channel_id="UCP4rilfFKdjXRC1guWNZ85g",
        official_url="https://www.youtube.com/channel/UCP4rilfFKdjXRC1guWNZ85g",
        tier="channel_id_verified",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.almasryalyoum.com/",
        note="Official Al-Masry Al-Youm homepage links this exact channel ID, matching the research CSV (checked 2026-12-01).",
    ),
}

_PUBLISHER_LINKED = {
    "BBC News عربي": VerificationOverride(
        channel_id="UCelk6aHijZq-GJBBB9YpReA",
        official_url="https://www.youtube.com/channel/UCelk6aHijZq-GJBBB9YpReA",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.bbc.com/arabic",
        note=(
            "Official BBC Arabic page links youtube.com/bbcarabic. The research CSV and the "
            "cached discovery record independently associate this channel ID with the same title."
        ),
    ),
    "Youm7 / VideoYoum7": VerificationOverride(
        official_url="https://www.youtube.com/user/mubasheryoum7",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.youm7.com/",
        note=(
            "Official Youm7 homepage links the legacy /user/mubasheryoum7 URL. The CSV ID "
            "UCbnJMCY2WSvvGdqWrOjo8oQ is not used because it conflicts with the publisher link."
        ),
        use_research_channel_id=False,
    ),
    "DW Arabic": VerificationOverride(
        official_url="https://www.youtube.com/deutschewellearabic",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.dw.com/ar/",
        note="Official DW Arabic page links youtube.com/deutschewellearabic; no exact channel ID was exposed.",
    ),
    "Asharq News": VerificationOverride(
        official_url="https://www.youtube.com/c/asharqnews",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://asharq.com/",
        note="Official Asharq page links youtube.com/c/asharqnews; no exact channel ID was exposed.",
    ),
    "TRT عربي": VerificationOverride(
        official_url="https://www.youtube.com/trtarabi",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.trtarabi.com/",
        note="Official TRT Arabi page links youtube.com/trtarabi; no exact channel ID was exposed.",
    ),
    "RT Arabic": VerificationOverride(
        official_url="https://www.youtube.com/RTarabic",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://arabic.rt.com/",
        note="Official RT Arabic page links youtube.com/RTarabic; no exact channel ID was exposed.",
    ),
    "CGTN Arabic": VerificationOverride(
        official_url="https://www.youtube.com/CGTNArabic",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://arabic.cgtn.com/",
        note="Official CGTN Arabic page links youtube.com/CGTNArabic; no exact channel ID was exposed.",
    ),
    "Roya News": VerificationOverride(
        official_url="https://www.youtube.com/royatv",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://roya.tv/",
        note="Official Roya page links youtube.com/royatv; no exact channel ID was exposed.",
    ),
    "Al Watan News": VerificationOverride(
        official_url="https://www.youtube.com/user/ElWatanNews",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.elwatannews.com/",
        note="Official Al Watan homepage links the legacy /user/ElWatanNews URL; no exact channel ID was exposed.",
    ),
    "Al Wafd": VerificationOverride(
        official_url="https://www.youtube.com/user/wafdvideo",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.alwafd.news/",
        note="Official Al Wafd homepage links the legacy /user/wafdvideo URL; no exact channel ID was exposed.",
    ),
    "Al Dostor": VerificationOverride(
        official_url="https://www.youtube.com/user/aldostornews",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.dostor.org/",
        note=(
            "Official Al Dostor page exposed the legacy /user/aldostornews URL in the Phase 2 "
            "footer check; the homepage recheck showed embedded videos rather than the footer link."
        ),
    ),
    "Vetogate": VerificationOverride(
        official_url="https://www.youtube.com/user/VetogateOfficial",
        tier="publisher_linked_url",
        status="identity_verified",
        ownership="verified",
        evidence_url="https://www.vetogate.com/",
        note="Official Vetogate homepage links the legacy /user/VetogateOfficial URL; no exact channel ID was exposed.",
    ),
}

_NEEDS_REVIEW = {
    "eXtra News": VerificationOverride(
        channel_id="UCGyS7uRX_tmdfAgf-4tsUlg",
        official_url="https://www.youtube.com/channel/UCGyS7uRX_tmdfAgf-4tsUlg",
        tier="research_only",
        status="needs_review",
        ownership="reported",
        note=(
            "The UMS TV-channel listing confirms the outlet, but its recheck exposed no YouTube "
            "link. The earlier identity_verified registry status is downgraded to needs_review."
        ),
    ),
    "Al Qahera News": VerificationOverride(
        official_url="https://www.youtube.com/@AlQaheraNews",
        tier="research_only",
        status="needs_review",
        ownership="reported",
        note="Handle and UMS relationship are reported; no publisher-controlled YouTube link was observed.",
    ),
    "Sada El Balad TV": VerificationOverride(
        channel_id="UCJWuV-EkLmRrGZ4afwUBenw",
        official_url="https://www.youtube.com/channel/UCJWuV-EkLmRrGZ4afwUBenw",
        tier="conflict",
        status="needs_review",
        ownership="unknown",
        note=(
            "Conflicting candidates: the CSV lists UCJWuV-EkLmRrGZ4afwUBenw while the research "
            "evidence URL and cached discovery show UCnjNNx-gJM7IAaPsqJ2x5Vw. Neither is verified."
        ),
    ),
    "Al Nahar": VerificationOverride(
        channel_id="UCtpL6HyBK-z16GbJguHf3JQ",
        official_url="https://www.youtube.com/channel/UCtpL6HyBK-z16GbJguHf3JQ",
        tier="research_only",
        status="needs_review",
        ownership="unknown",
        note="Only a YouTube candidate URL is available; no publisher-controlled page confirms it.",
    ),
    "Luxor News Portal": VerificationOverride(
        channel_id="UCi9OXySC6SaQ14sgurXZzwg",
        official_url="https://www.youtube.com/channel/UCi9OXySC6SaQ14sgurXZzwg",
        tier="research_only",
        status="needs_review",
        ownership="unknown",
        note="Only a YouTube search result is available; no publisher-controlled page confirms it.",
    ),
}

_EXCLUDED = {
    "Alhurra": "Activity was materially affected in 2025; the research inventory explicitly says not to shortlist without current activity verification.",
    "Al Jazeera Mubasher Misr": "Historic / legacy Egypt channel listing; no current channel status was established.",
    "Alexandria local news (candidate group)": "Coverage-gap placeholder, not a single channel; no specific publisher or channel was identified.",
    "Upper Egypt local news (candidate group)": "Coverage-gap placeholder, not a region-wide channel; the Luxor lead is already represented separately.",
}

_OVERRIDES: dict[str, VerificationOverride] = {
    **_EXACT_IDENTITY,
    **_PUBLISHER_LINKED,
    **_NEEDS_REVIEW,
    **{
        name: VerificationOverride(
            tier="excluded",
            status="excluded",
            ownership="unknown",
            excluded_reason=reason,
        )
        for name, reason in _EXCLUDED.items()
    },
}


def _map_research_score(value: str) -> float:
    try:
        numeric = float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0
    numeric = max(1.0, min(5.0, numeric))
    return round((numeric - 1.0) * 25.0, 2)


def _optional_float(value: str) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _split_urls(value: str) -> tuple[str, ...]:
    return tuple(
        item.strip()
        for item in re.split(r"\s*;\s*", value or "")
        if item.strip().startswith("http")
    )


def _research_urls(value: str) -> tuple[str, ...]:
    return tuple(
        url for url in _split_urls(value)
        if "youtube.com" not in url and "youtu.be" not in url
    )


def _slug(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", (value or "").casefold()).strip("-")
    return text or "candidate"


def _source_type(category: str) -> str:
    text = (category or "").casefold()
    if "journalist" in text or "reporter" in text:
        return "independent_journalist"
    if "regional" in text or "local" in text:
        return "regional_or_local_source"
    if "newspaper" in text or "publisher" in text or "digital-native" in text:
        return "publisher_or_digital_media"
    if "broadcaster" in text or "tv" in text:
        return "broadcaster"
    if "agency" in text:
        return "news_agency"
    if "individual" in text or "creator" in text:
        return "independent_creator"
    return "other_news_source"


def _country_and_parent(value: str) -> tuple[str, str]:
    country, _, parent = (value or "").partition(" / ")
    return country.strip(), parent.strip()


def _topics(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in re.split(r"[;\n]", value or "") if part.strip())


def _criterion(
    name: str,
    score: float,
    rationale: str,
    urls: Sequence[str],
    confidence: str,
) -> CriterionEvidence:
    return CriterionEvidence(
        score=score,
        rationale=f"{CRITERION_LABELS[name]}: {rationale}",
        evidence_urls=tuple(urls),
        confidence=confidence,
    )


def _profile_from_row(row: Mapping[str, str], index: int) -> SeedCandidate:
    name = (row.get("Candidate") or "").strip()
    if not name:
        raise ValueError("research row has no Candidate")
    override = _OVERRIDES.get(name, VerificationOverride())
    csv_id = (row.get("Channel ID") or "").strip()
    channel_id = override.channel_id or (csv_id if override.use_research_channel_id else "")
    official_url = override.official_url or (row.get("YouTube channel URL") or "").strip()
    if override.use_research_channel_id is False and not override.channel_id:
        official_url = override.official_url
        if official_url.startswith("https://www.youtube.com/channel/"):
            official_url = ""
    if channel_id and not official_url:
        official_url = f"https://www.youtube.com/channel/{channel_id}"
    country, parent = _country_and_parent(row.get("Organization country / parent (evidence status)") or "")
    research_urls = _research_urls(row.get("Evidence / source URLs") or "")
    all_urls = _split_urls(row.get("Evidence / source URLs") or "")
    ownership_text = (row.get("Ownership classification") or "").casefold()
    ownership = override.ownership or (
        "reported" if ("reported" in ownership_text or "organization named" in ownership_text) else "unknown"
    )

    egypt_score = _map_research_score(row.get("Egypt relevance (1-5)") or "")
    breadth_score = _map_research_score(row.get("Breadth (1-5)") or "")
    activity_score = _map_research_score(row.get("Recent activity (1-5; provisional)") or "")
    credibility_score = _map_research_score(row.get("Credibility / ownership evidence (1-5)") or "")
    coverage_score = _map_research_score(row.get("Coverage within Egypt (1-5)") or "")
    language = (row.get("Language") or "Arabic").strip()
    arabic_relevant = "arabic" in language.casefold() or language.casefold().startswith("ar")

    credibility_confidence = "low"
    if override.tier == "channel_id_verified":
        credibility_score = max(credibility_score, 90.0)
        credibility_confidence = "high"
    elif override.tier == "publisher_linked_url":
        credibility_score = max(credibility_score, 80.0)
        credibility_confidence = "medium"
    elif override.tier == "conflict":
        credibility_score = min(credibility_score, 30.0)

    scores = {
        "egypt_relevance": _criterion(
            "egypt_relevance",
            egypt_score,
            f"research worksheet rating {row.get('Egypt relevance (1-5)') or '?'} / 5, converted linearly; not measured from a content sample",
            research_urls,
            "low",
        ),
        "credibility": _criterion(
            "credibility",
            credibility_score,
            (
                "publisher-controlled page links the channel; research credibility rating "
                f"{row.get('Credibility / ownership evidence (1-5)') or '?'} / 5"
                if override.tier in {"channel_id_verified", "publisher_linked_url"}
                else f"research worksheet rating {row.get('Credibility / ownership evidence (1-5)') or '?'} / 5; ownership not independently audited"
            ),
            (override.evidence_url,) if override.evidence_url else research_urls,
            credibility_confidence,
        ),
        "publishing_activity": _criterion(
            "publishing_activity",
            activity_score,
            f"provisional research rating {row.get('Recent activity (1-5; provisional)') or '?'} / 5; upload cadence was not sampled",
            research_urls,
            "low",
        ),
        "arabic_relevance": _criterion(
            "arabic_relevance",
            85.0 if arabic_relevant else 0.0,
            f"research describes the service as {language}; channel content was not sampled in Phase 2",
            research_urls,
            "low",
        ),
        "diversity": _criterion(
            "diversity",
            breadth_score,
            f"provisional research breadth rating {row.get('Breadth (1-5)') or '?'} / 5 used as a proxy for geographic and topic diversity; not measured",
            research_urls,
            "low",
        ),
    }

    candidate_key = f"youtube:{channel_id}" if channel_id else f"research:{_slug(name)}"
    profile = ChannelProfile(
        candidate_key=candidate_key,
        channel_name=name,
        official_channel_url=official_url,
        channel_id=channel_id,
        parent_media_organization=parent,
        content_owner=parent,
        ownership_evidence_status=ownership,
        organization_country=country,
        language=language,
        news_category=(row.get("Category") or "").strip(),
        geographic_coverage=(row.get("Geographic reporting coverage") or "").strip(),
        editorial_topics=_topics(row.get("Main topics (scope-level; confirm per channel)") or ""),
        last_activity_observed_at=None,
        activity_evidence_note="Provisional research rating only; no API or upload-cadence observation.",
        verification_status=override.status,
        verification_tier=override.tier,
        identity_evidence_url=override.evidence_url,
        identity_evidence_note=override.note or (row.get("Verification status / caveat") or "").strip(),
        research_scores={
            "egypt_relevance": egypt_score,
            "breadth": breadth_score,
            "publishing_activity": activity_score,
            "coverage_within_egypt": coverage_score,
            "ownership_credibility": credibility_score,
        },
        research_provisional_score=_optional_float(row.get("Weighted score / 100 (provisional)") or ""),
        evidence_urls=all_urls,
        source_type=_source_type(row.get("Category") or ""),
        notes="; ".join(filter(None, [
            (row.get("Verification status / caveat") or "").strip(),
            override.note,
        ])),
        scores=scores,
    )
    return SeedCandidate(profile=profile, research_row=row, override=override, source_rank=index)


def build_seed_candidates(path: Path = RESEARCH_CSV) -> list[SeedCandidate]:
    """Load the 52 research rows without inventing identities or permissions."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    candidates: list[SeedCandidate] = []
    used_keys: dict[str, int] = {}
    for index, row in enumerate(rows, start=1):
        candidate = _profile_from_row(row, index)
        key = candidate.profile.candidate_key
        if key in used_keys:
            used_keys[key] += 1
            candidate.profile.candidate_key = f"{key}-{used_keys[key]}"
        else:
            used_keys[key] = 1
        candidates.append(candidate)
    return candidates


def _rows(conn, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(sql, tuple(params))
        return [dict(row) for row in cur.fetchall()]


def assert_disposable_database(conn) -> str:
    row = _rows(conn, "SELECT current_database() AS name")
    name = str(row[0]["name"]) if row else ""
    if not name or not name.casefold().endswith(DEMO_DATABASE_SUFFIXES):
        raise RuntimeError(
            f"refusing to seed non-disposable database {name!r}; "
            f"expected a name ending in {DEMO_DATABASE_SUFFIXES}"
        )
    return name


def _find_existing(existing: Sequence[Mapping[str, Any]], candidate: SeedCandidate) -> Mapping[str, Any] | None:
    channel_id = candidate.profile.channel_id
    url = candidate.profile.official_channel_url
    key = candidate.profile.candidate_key
    if channel_id:
        for row in existing:
            if str(row.get("channel_id") or "") == channel_id:
                return row
    if url:
        for row in existing:
            if str(row.get("official_channel_url") or "") == url:
                return row
    for row in existing:
        if str(row.get("candidate_key") or "") == key:
            return row
    return None


def _score_payload(score: ChannelScore) -> dict[str, Any]:
    return {
        "criteria": {name: evidence.as_dict() for name, evidence in score.criterion_scores.items()},
        "missing_criteria": list(score.missing_criteria),
        "evidence_coverage": score.evidence_coverage,
        "weighted_score": score.weighted_score,
        "weights": CRITERION_WEIGHTS,
        "method": "weighted_mean_of_available_criteria",
        "research_provisional_score": score.profile.research_provisional_score,
    }


def _upsert_channel(conn, candidate: SeedCandidate, score: ChannelScore, *, now: datetime) -> int:
    profile = candidate.profile
    excluded = profile.verification_status == "excluded"
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO youtube_channel_registry (
                candidate_key, channel_name, official_channel_url, channel_id,
                parent_media_organization, content_owner, ownership_evidence_status,
                organization_country, language, dialect, news_category,
                geographic_coverage, editorial_topics, last_activity_observed_at,
                activity_evidence_note, verification_status, egypt_relevance_score,
                breadth_score, publishing_activity_score, egypt_geographic_coverage_score,
                ownership_credibility_score, ranking_score, ranking_position,
                inclusion_reason, exclusion_reason, api_ingestion_enabled,
                researched_at, reviewed_at, verification_tier, classification,
                source_type, publisher_name, identity_evidence_url,
                identity_evidence_note, research_provisional_score, score_breakdown,
                score_confidence, verified_ranking_position, last_scored_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, NULL, %s, %s, FALSE, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, NULL, %s
            )
            ON CONFLICT (candidate_key) DO UPDATE SET
                channel_name = EXCLUDED.channel_name,
                official_channel_url = EXCLUDED.official_channel_url,
                channel_id = EXCLUDED.channel_id,
                parent_media_organization = EXCLUDED.parent_media_organization,
                content_owner = EXCLUDED.content_owner,
                ownership_evidence_status = EXCLUDED.ownership_evidence_status,
                organization_country = EXCLUDED.organization_country,
                language = EXCLUDED.language,
                news_category = EXCLUDED.news_category,
                geographic_coverage = EXCLUDED.geographic_coverage,
                editorial_topics = EXCLUDED.editorial_topics,
                activity_evidence_note = EXCLUDED.activity_evidence_note,
                verification_status = EXCLUDED.verification_status,
                egypt_relevance_score = EXCLUDED.egypt_relevance_score,
                breadth_score = EXCLUDED.breadth_score,
                publishing_activity_score = EXCLUDED.publishing_activity_score,
                egypt_geographic_coverage_score = EXCLUDED.egypt_geographic_coverage_score,
                ownership_credibility_score = EXCLUDED.ownership_credibility_score,
                ranking_score = EXCLUDED.ranking_score,
                inclusion_reason = EXCLUDED.inclusion_reason,
                exclusion_reason = EXCLUDED.exclusion_reason,
                researched_at = EXCLUDED.researched_at,
                reviewed_at = EXCLUDED.reviewed_at,
                verification_tier = EXCLUDED.verification_tier,
                classification = EXCLUDED.classification,
                source_type = EXCLUDED.source_type,
                publisher_name = EXCLUDED.publisher_name,
                identity_evidence_url = EXCLUDED.identity_evidence_url,
                identity_evidence_note = EXCLUDED.identity_evidence_note,
                research_provisional_score = EXCLUDED.research_provisional_score,
                score_breakdown = EXCLUDED.score_breakdown,
                score_confidence = EXCLUDED.score_confidence,
                last_scored_at = EXCLUDED.last_scored_at,
                updated_at = NOW()
            RETURNING id
            """,
            (
                profile.candidate_key,
                profile.channel_name,
                profile.official_channel_url or None,
                profile.channel_id or None,
                profile.parent_media_organization or None,
                profile.content_owner or None,
                profile.ownership_evidence_status,
                profile.organization_country or None,
                profile.language or None,
                None,
                profile.news_category or None,
                profile.geographic_coverage or None,
                list(profile.editorial_topics),
                None,
                profile.activity_evidence_note or None,
                profile.verification_status,
                _optional_float(candidate.research_row.get("Egypt relevance (1-5)") or ""),
                _optional_float(candidate.research_row.get("Breadth (1-5)") or ""),
                _optional_float(candidate.research_row.get("Recent activity (1-5; provisional)") or ""),
                _optional_float(candidate.research_row.get("Coverage within Egypt (1-5)") or ""),
                _optional_float(candidate.research_row.get("Credibility / ownership evidence (1-5)") or ""),
                None if excluded else score.weighted_score,
                None if excluded else (
                    "publisher_controlled_identity_verified_transcript_reuse_requires_separate_policy"
                    if profile.verified else
                    "research_candidate_identity_and_activity_need_review"
                ),
                candidate.override.excluded_reason or None,
                now,
                now if profile.verified else None,
                profile.verification_tier,
                score.classification,
                profile.source_type,
                profile.parent_media_organization or None,
                profile.identity_evidence_url or None,
                profile.identity_evidence_note or None,
                profile.research_provisional_score,
                Json(_score_payload(score)),
                score.confidence,
                now,
            ),
        )
        return int(cur.fetchone()["id"])


def _insert_registry_evidence(conn, candidate: SeedCandidate, registry_id: int, *, now: datetime) -> None:
    profile = candidate.profile
    rows: list[tuple[Any, ...]] = []
    if profile.identity_evidence_url:
        rows.append((
            registry_id, "identity", "organization_primary", "Publisher-controlled identity page",
            profile.identity_evidence_url, profile.identity_evidence_note, now,
        ))
        rows.append((
            registry_id, "ownership", "organization_primary", "Publisher-controlled identity page",
            profile.identity_evidence_url, profile.identity_evidence_note, now,
        ))
    research_urls = _research_urls(candidate.research_row.get("Evidence / source URLs") or "")
    primary = research_urls[0] if research_urls else ""
    if primary:
        rows.extend([
            (registry_id, "country", "independent", "Research inventory", primary,
             "Country/parent from the research worksheet; not an API observation.", now),
            (registry_id, "language", "independent", "Research inventory", primary,
             "Language is stated in the research worksheet and was not sampled.", now),
            (registry_id, "coverage", "independent", "Research inventory", primary,
             "Geographic coverage is a research candidate, not a measured footprint.", now),
            (registry_id, "topics", "independent", "Research inventory", primary,
             "Topics are scope-level research notes, not a content analysis.", now),
            (registry_id, "activity", "independent", "Research inventory", primary,
             "Provisional activity rating only; no recent uploads were sampled.", now),
            (registry_id, "other", "independent", "Research inventory", primary,
             profile.notes or "Research caveat retained without adding identity or permission.", now),
        ])
    if not rows:
        return
    with conn.cursor() as cur:
        for registry_id_value, role, source_class, title, url, note, observed_at in rows:
            cur.execute(
                """
                INSERT INTO youtube_channel_registry_evidence
                    (registry_channel_id, evidence_role, source_class, source_title,
                     source_url, evidence_note, observed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (registry_channel_id, evidence_role, source_url)
                DO UPDATE SET
                    source_class = EXCLUDED.source_class,
                    source_title = EXCLUDED.source_title,
                    evidence_note = EXCLUDED.evidence_note,
                    observed_at = EXCLUDED.observed_at
                """,
                (registry_id_value, role, source_class, title, url, note, observed_at),
            )


def _replace_score_evidence(conn, registry_id: int, score: ChannelScore, *, now: datetime) -> None:
    with conn.cursor() as cur:
        for name, evidence in score.criterion_scores.items():
            cur.execute(
                """
                INSERT INTO youtube_channel_score_evidence
                    (registry_channel_id, criterion, score, weight, rationale,
                     evidence_urls, confidence, observed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (registry_channel_id, criterion) DO UPDATE SET
                    score = EXCLUDED.score,
                    weight = EXCLUDED.weight,
                    rationale = EXCLUDED.rationale,
                    evidence_urls = EXCLUDED.evidence_urls,
                    confidence = EXCLUDED.confidence,
                    observed_at = EXCLUDED.observed_at
                """,
                (
                    registry_id, name, evidence.score, CRITERION_WEIGHTS[name],
                    evidence.rationale, list(evidence.evidence_urls), evidence.confidence, now,
                ),
            )
        cur.execute(
            """
            DELETE FROM youtube_channel_score_evidence
             WHERE registry_channel_id = %s
               AND NOT (criterion = ANY(%s))
            """,
            (registry_id, list(score.criterion_scores)),
        )


def _rank_channels(conn) -> dict[str, int]:
    rows = _rows(
        conn,
        """
        SELECT id, channel_name, ranking_score, verification_status
          FROM youtube_channel_registry
         WHERE verification_status <> 'excluded'
         ORDER BY ranking_score DESC NULLS LAST, channel_name
        """,
    )
    verified = [row for row in rows if row["verification_status"] == "identity_verified"]
    with conn.cursor() as cur:
        for position, row in enumerate(rows, start=1):
            cur.execute(
                "UPDATE youtube_channel_registry SET ranking_position = %s WHERE id = %s",
                (position, row["id"]),
            )
        for position, row in enumerate(verified, start=1):
            cur.execute(
                "UPDATE youtube_channel_registry SET verified_ranking_position = %s WHERE id = %s",
                (position, row["id"]),
            )
        cur.execute(
            """UPDATE youtube_channel_registry
                  SET verified_ranking_position = NULL
                WHERE verification_status <> 'identity_verified'"""
        )
    return {"ranked": len(rows), "verified": len(verified)}


def _seed_demo_policy(conn, *, now: datetime) -> dict[str, Any] | None:
    """Attach a clearly synthetic policy to the Phase 1 demo transcript only."""
    docs = _rows(
        conn,
        """
        SELECT id, source_item_id, original_url, title, published_at
          FROM source_documents
         WHERE source_type = 'youtube'
           AND title ILIKE '%%SYNTHETIC TEST FIXTURE%%'
         ORDER BY id LIMIT 1
        """,
    )
    if not docs:
        return None
    doc = docs[0]
    transcripts = _rows(
        conn,
        """
        SELECT id, timestamps_available
          FROM document_transcripts
         WHERE source_document_id = %s AND is_active
         ORDER BY id DESC LIMIT 1
        """,
        (doc["id"],),
    )
    if not transcripts:
        return None
    transcript = transcripts[0]
    video_id = str(doc["source_item_id"])
    operations = ["retain", "transcribe", "analyze", "embed", "retrieve", "display", "aggregate"]
    retention_until = now + timedelta(days=30)
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO youtube_source_policies (
                policy_reference, channel_name, channel_id, publisher_name, video_id,
                policy_scope, authorization_basis, allowed_operations, retention_policy,
                retention_until, reviewer, reviewed_at, evidence_url, status, expires_at, notes
            ) VALUES (
                %s, %s, %s, %s, %s, 'video', 'creator_supplied', %s, 'until',
                %s, %s, %s, %s, 'active', %s, %s
            )
            ON CONFLICT (policy_reference) DO UPDATE SET
                channel_name = EXCLUDED.channel_name,
                channel_id = EXCLUDED.channel_id,
                publisher_name = EXCLUDED.publisher_name,
                video_id = EXCLUDED.video_id,
                policy_scope = EXCLUDED.policy_scope,
                authorization_basis = EXCLUDED.authorization_basis,
                allowed_operations = EXCLUDED.allowed_operations,
                retention_policy = EXCLUDED.retention_policy,
                retention_until = EXCLUDED.retention_until,
                reviewer = EXCLUDED.reviewer,
                reviewed_at = EXCLUDED.reviewed_at,
                evidence_url = EXCLUDED.evidence_url,
                status = EXCLUDED.status,
                expires_at = EXCLUDED.expires_at,
                notes = EXCLUDED.notes,
                updated_at = NOW()
            RETURNING id
            """,
            (
                SYNTHETIC_POLICY_REFERENCE,
                "Synthetic YouTube Demo Fixture",
                "SYNTHETIC-DEMO-CHANNEL",
                "Phase 1 synthetic local fixture",
                video_id,
                Json(operations),
                retention_until,
                "SYNTHETIC TEST ONLY - not a production rights reviewer",
                now,
                "https://example.invalid/synthetic-test-only-grant",
                retention_until,
                "Synthetic Phase 1 transcript fixture. Not a real rights grant; demo database only.",
            ),
        )
        policy_id = int(cur.fetchone()["id"])
        cur.execute(
            """
            INSERT INTO youtube_video_acquisitions (
                video_id, channel_id, channel_name, title, published_at, video_url,
                publisher_transcript_available, youtube_caption_available, caption_language,
                caption_kind, transcript_acquired, transcript_id, transcript_provenance,
                transcript_has_timestamps, transcript_indexed, media_available,
                media_authorized, media_source_note, processing_provider,
                processing_job_approved, processing_service_approved, source_policy_id,
                status, status_reason, next_action, availability_checked,
                last_assessed_at, updated_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s, TRUE, FALSE, 'ar', 'creator_provided_caption',
                TRUE, %s, 'creator_provided_caption', %s, TRUE, FALSE, FALSE,
                'No media download; synthetic creator-caption fixture.', 'cohere',
                FALSE, FALSE, %s, 'ready_for_rag', %s, 'none', TRUE, %s, %s
            )
            ON CONFLICT (video_id) DO UPDATE SET
                channel_id = EXCLUDED.channel_id,
                channel_name = EXCLUDED.channel_name,
                title = EXCLUDED.title,
                published_at = EXCLUDED.published_at,
                video_url = EXCLUDED.video_url,
                publisher_transcript_available = EXCLUDED.publisher_transcript_available,
                youtube_caption_available = EXCLUDED.youtube_caption_available,
                caption_language = EXCLUDED.caption_language,
                caption_kind = EXCLUDED.caption_kind,
                transcript_acquired = EXCLUDED.transcript_acquired,
                transcript_id = EXCLUDED.transcript_id,
                transcript_provenance = EXCLUDED.transcript_provenance,
                transcript_has_timestamps = EXCLUDED.transcript_has_timestamps,
                transcript_indexed = EXCLUDED.transcript_indexed,
                media_available = EXCLUDED.media_available,
                media_authorized = EXCLUDED.media_authorized,
                media_source_note = EXCLUDED.media_source_note,
                processing_provider = EXCLUDED.processing_provider,
                processing_job_approved = EXCLUDED.processing_job_approved,
                processing_service_approved = EXCLUDED.processing_service_approved,
                source_policy_id = EXCLUDED.source_policy_id,
                status = EXCLUDED.status,
                status_reason = EXCLUDED.status_reason,
                next_action = EXCLUDED.next_action,
                availability_checked = EXCLUDED.availability_checked,
                last_assessed_at = EXCLUDED.last_assessed_at,
                updated_at = EXCLUDED.updated_at
            RETURNING id
            """,
            (
                video_id,
                "SYNTHETIC-DEMO-CHANNEL",
                "Synthetic YouTube Demo Fixture",
                str(doc["title"]),
                doc["published_at"],
                str(doc["original_url"]),
                transcript["id"],
                bool(transcript.get("timestamps_available", True)),
                policy_id,
                "synthetic_demo_transcript_indexed_and_policy_active",
                now,
                now,
            ),
        )
        cur.execute(
            """
            INSERT INTO youtube_acquisition_events (video_id, from_status, to_status, reason, actor)
            SELECT %s, NULL, 'ready_for_rag', %s, 'seed_demo_fixture'
            WHERE NOT EXISTS (
                SELECT 1 FROM youtube_acquisition_events
                 WHERE video_id = %s AND to_status = 'ready_for_rag' AND reason = %s
            )
            """,
            (
                video_id,
                "synthetic_demo_transcript_indexed_and_policy_active",
                video_id,
                "synthetic_demo_transcript_indexed_and_policy_active",
            ),
        )
    return {
        "video_id": video_id,
        "policy_reference": SYNTHETIC_POLICY_REFERENCE,
        "transcript_id": int(transcript["id"]),
        "status": "ready_for_rag",
        "synthetic": True,
    }


def seed_registry(conn, *, now: datetime | None = None) -> dict[str, Any]:
    """Upsert all research rows, scores, evidence, and the synthetic demo fixture."""
    current = now or datetime.now(timezone.utc)
    database = assert_disposable_database(conn)
    if not phase2_schema_ready(conn):
        raise RuntimeError("migration 007 is not applied to this database")
    candidates = build_seed_candidates()
    existing = _rows(conn, "SELECT id, candidate_key, channel_id, official_channel_url FROM youtube_channel_registry")
    scored: list[ChannelScore] = []
    seeded: list[dict[str, Any]] = []
    for candidate in candidates:
        match = _find_existing(existing, candidate)
        if match:
            candidate.profile.candidate_key = str(match["candidate_key"])
        candidate_score = score_channel(candidate.profile)
        scored.append(candidate_score)
        registry_id = _upsert_channel(conn, candidate, candidate_score, now=current)
        _insert_registry_evidence(conn, candidate, registry_id, now=current)
        _replace_score_evidence(conn, registry_id, candidate_score, now=current)
        seeded.append({
            "candidate_key": candidate.profile.candidate_key,
            "channel_name": candidate.profile.channel_name,
            "verification_status": candidate.profile.verification_status,
            "verification_tier": candidate.profile.verification_tier,
            "score": candidate_score.weighted_score,
            "evidence_coverage": candidate_score.evidence_coverage,
            "missing_criteria": list(candidate_score.missing_criteria),
        })
    ranking = _rank_channels(conn)
    demo = _seed_demo_policy(conn, now=current)
    return {
        "database": database,
        "seeded": len(seeded),
        "verified": sum(1 for item in seeded if item["verification_status"] == "identity_verified"),
        "provisional": sum(1 for item in seeded if item["verification_status"] not in {"identity_verified", "excluded"}),
        "excluded": sum(1 for item in seeded if item["verification_status"] == "excluded"),
        "ranking": ranking,
        "demo_fixture": demo,
        "channels": seeded,
    }


def _connect(database: str):
    config = get_db_config()
    if database:
        os.environ["GOLD_DB_NAME"] = database
        config = get_db_config()
    config["dbname"] = database or config["dbname"]
    return psycopg2.connect(**config, cursor_factory=RealDictCursor, connect_timeout=10)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed the Phase 2 YouTube registry in the demo database.")
    parser.add_argument("--database", default=os.environ.get("GOLD_DB_NAME", ""), help="Disposable demo database name")
    args = parser.parse_args(argv)
    if not args.database:
        parser.error("--database is required (or set GOLD_DB_NAME)")
    with _connect(args.database) as conn:
        result = seed_registry(conn)
    print(f"Seeded {result['seeded']} rows in {result['database']}: "
          f"{result['verified']} verified, {result['provisional']} provisional, {result['excluded']} excluded")
    if result["demo_fixture"]:
        print(f"Synthetic demo fixture: {result['demo_fixture']['video_id']} -> ready_for_rag")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
