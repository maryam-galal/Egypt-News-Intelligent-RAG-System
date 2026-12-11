"""Evidence-based scoring for the Egypt-focused YouTube channel registry.

The module is deliberately offline and deterministic. It does not call YouTube,
does not read statistics from an API, and does not infer ownership from a channel
name. Every criterion carries a rationale, evidence references, and a confidence
level. A channel is eligible for the verified ranking only when its identity has
a publisher-controlled cross-link (or an earlier reviewed registry record); a
research-only lead can still be scored, but it is kept in the provisional list.

The seven weights below are the requested Phase 2 scoring model:

    Egypt relevance                 25%
    Credibility and reliability     20%
    Publishing activity             15%
    Arabic relevance                10%
    Geographic and topic diversity  10%
    Original reporting              10%
    Transcript availability         10%
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

CRITERION_WEIGHTS: dict[str, float] = {
    "egypt_relevance": 0.25,
    "credibility": 0.20,
    "publishing_activity": 0.15,
    "arabic_relevance": 0.10,
    "diversity": 0.10,
    "original_reporting": 0.10,
    "transcript_availability": 0.10,
}

CRITERION_LABELS: dict[str, str] = {
    "egypt_relevance": "Egypt relevance",
    "credibility": "Credibility and reliability",
    "publishing_activity": "Publishing activity",
    "arabic_relevance": "Arabic relevance",
    "diversity": "Geographic and topic diversity",
    "original_reporting": "Original reporting",
    "transcript_availability": "Transcript availability",
}

VERIFIED_TIERS = frozenset({
    "channel_id_verified",
    "publisher_linked_url",
    "research_verified",
})

ALL_TIERS = frozenset({
    *VERIFIED_TIERS,
    "research_only",
    "conflict",
    "excluded",
})

CONFIDENCE_RANK = {"high": 3, "medium": 2, "low": 1}

ARAB_COUNTRIES = frozenset({
    "egypt", "qatar", "saudi arabia", "united arab emirates", "uae", "jordan",
    "lebanon", "kuwait", "bahrain", "oman", "yemen", "iraq", "syria",
    "palestine", "sudan", "libya", "tunisia", "algeria", "morocco",
    "mauritania", "somalia", "djibouti", "comoros",
})

EGYPT_MARKERS = ("egypt", "مصر", "misr")
ARABIC_MARKERS = ("arabic", "العربية", "عربي", "ar")

_CRITERION_ALIASES = {
    "geographic_topic_diversity": "diversity",
    "geographic_and_topic_diversity": "diversity",
    "topic_diversity": "diversity",
    "transcript": "transcript_availability",
}


def _score(value: float) -> float:
    value = round(float(value), 2)
    if not 0 <= value <= 100:
        raise ValueError("criterion score must be between 0 and 100")
    return value


@dataclass(frozen=True, slots=True)
class CriterionEvidence:
    """One criterion score plus the evidence a reviewer can inspect."""

    score: float
    rationale: str
    evidence_urls: tuple[str, ...] = ()
    confidence: str = "medium"

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", _score(self.score))
        if not (self.rationale or "").strip():
            raise ValueError("every criterion score requires a rationale")
        if self.confidence not in CONFIDENCE_RANK:
            raise ValueError("confidence must be high, medium, or low")
        cleaned = tuple(dict.fromkeys(url.strip() for url in self.evidence_urls if url and url.strip()))
        object.__setattr__(self, "evidence_urls", cleaned)

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "rationale": self.rationale,
            "evidence_urls": list(self.evidence_urls),
            "confidence": self.confidence,
        }


@dataclass(slots=True)
class ChannelProfile:
    """Research identity and criterion evidence for one channel candidate."""

    candidate_key: str
    channel_name: str
    official_channel_url: str = ""
    channel_id: str = ""
    parent_media_organization: str = ""
    content_owner: str = ""
    ownership_evidence_status: str = "unknown"
    organization_country: str = ""
    language: str = ""
    news_category: str = ""
    geographic_coverage: str = ""
    editorial_topics: tuple[str, ...] = ()
    last_activity_observed_at: str | None = None
    activity_evidence_note: str = ""
    verification_status: str = "candidate"
    verification_tier: str = "research_only"
    identity_evidence_url: str = ""
    identity_evidence_note: str = ""
    research_scores: dict[str, float] = field(default_factory=dict)
    research_provisional_score: float | None = None
    evidence_urls: tuple[str, ...] = ()
    source_type: str = "unknown"
    notes: str = ""
    scores: dict[str, CriterionEvidence] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (self.candidate_key or "").strip():
            raise ValueError("candidate_key is required")
        if not (self.channel_name or "").strip():
            raise ValueError("channel_name is required")
        if self.verification_tier not in ALL_TIERS:
            raise ValueError(f"unsupported verification tier: {self.verification_tier!r}")
        self.editorial_topics = tuple(str(topic).strip() for topic in self.editorial_topics if str(topic).strip())
        self.research_scores = {
            _CRITERION_ALIASES.get(str(key), str(key)): float(value)
            for key, value in (self.research_scores or {}).items()
        }
        self.evidence_urls = tuple(dict.fromkeys(url for url in self.evidence_urls if url))

    @property
    def verified(self) -> bool:
        return self.verification_tier in VERIFIED_TIERS and self.verification_status == "identity_verified"

    def criterion(self, name: str) -> CriterionEvidence | None:
        key = _CRITERION_ALIASES.get(name, name)
        return self.scores.get(key)


@dataclass(frozen=True, slots=True)
class ChannelScore:
    profile: ChannelProfile
    weighted_score: float
    criterion_scores: dict[str, CriterionEvidence]
    confidence: str
    verified: bool
    verification_tier: str
    classification: str
    missing_criteria: tuple[str, ...] = ()
    evidence_coverage: float = 0.0
    rank: int | None = None
    verified_rank: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_key": self.profile.candidate_key,
            "channel_name": self.profile.channel_name,
            "official_channel_url": self.profile.official_channel_url,
            "channel_id": self.profile.channel_id,
            "parent_media_organization": self.profile.parent_media_organization,
            "content_owner": self.profile.content_owner,
            "ownership_evidence_status": self.profile.ownership_evidence_status,
            "organization_country": self.profile.organization_country,
            "language": self.profile.language,
            "news_category": self.profile.news_category,
            "geographic_coverage": self.profile.geographic_coverage,
            "editorial_topics": list(self.profile.editorial_topics),
            "verification_status": self.profile.verification_status,
            "verification_tier": self.verification_tier,
            "identity_evidence_url": self.profile.identity_evidence_url,
            "identity_evidence_note": self.profile.identity_evidence_note,
            "classification": self.classification,
            "source_type": self.profile.source_type,
            "verified": self.verified,
            "weighted_score": self.weighted_score,
            "confidence": self.confidence,
            "evidence_coverage": self.evidence_coverage,
            "score_method": "weighted_mean_of_available_criteria",
            "rank": self.rank,
            "verified_rank": self.verified_rank,
            "missing_criteria": list(self.missing_criteria),
            "criterion_scores": {
                key: {
                    **value.as_dict(),
                    "weight": CRITERION_WEIGHTS[key],
                    "label": CRITERION_LABELS.get(key, key),
                }
                for key, value in self.criterion_scores.items()
            },
            "research_provisional_score": self.profile.research_provisional_score,
            "evidence_urls": list(self.profile.evidence_urls),
            "notes": self.profile.notes,
        }


@dataclass(frozen=True, slots=True)
class DuplicateGroup:
    key: str
    reason: str
    candidate_keys: tuple[str, ...]
    channel_names: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "reason": self.reason,
            "candidate_keys": list(self.candidate_keys),
            "channel_names": list(self.channel_names),
        }


def _normalize_name(value: str) -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", text)
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


def _normalize_url(value: str) -> str:
    if not value:
        return ""
    parsed = urlsplit(value.strip())
    host = parsed.netloc.casefold().removeprefix("www.").removeprefix("m.")
    path = re.sub(r"/+", "/", parsed.path).rstrip("/")
    # HTTP and HTTPS are the same identity target; normalize the scheme so a
    # legacy http link cannot hide a duplicate of the current https link.
    return urlunsplit(("https", host, path.casefold(), "", ""))


def _confidence_for(profile: ChannelProfile) -> str:
    if profile.verification_tier == "channel_id_verified":
        return "high"
    if profile.verification_tier in {"publisher_linked_url", "research_verified"}:
        return "medium"
    return "low"


def classify_channel(profile: ChannelProfile) -> str:
    """Classify a channel without changing its identity or ownership status."""
    country = (profile.organization_country or "").casefold()
    coverage = (profile.geographic_coverage or "").casefold()
    language = (profile.language or "").casefold()

    arabic = any(marker in language for marker in ARABIC_MARKERS) or language.startswith("ar")
    country_egypt = any(marker in country for marker in EGYPT_MARKERS)
    coverage_egypt = any(marker in coverage for marker in EGYPT_MARKERS)

    # A pan-Arab outlet's coverage sentence usually mentions Egypt. That does
    # not make the outlet Egyptian; classification follows the organization's
    # country first, and only falls back to coverage when the country is absent.
    if country_egypt and arabic:
        return "egyptian"
    if arabic and any(country.startswith(name) or name in country for name in ARAB_COUNTRIES):
        return "regional_arabic"
    if arabic:
        return "international_arabic"
    if country_egypt:
        return "egyptian_non_arabic"
    if coverage_egypt:
        return "egypt_coverage_non_arabic"
    if country or language:
        return "non_arabic"
    return "unclassified"


def score_channel(profile: ChannelProfile) -> ChannelScore:
    """Calculate the weighted mean of the criteria that actually have evidence.

    A missing criterion is not silently treated as zero. The score is
    renormalized over the available weights and ``evidence_coverage`` reports
    which share of the 100% model was measured. This keeps a channel with only
    identity and activity evidence from looking artificially strong or weak.
    """
    missing = tuple(name for name in CRITERION_WEIGHTS if name not in profile.scores)
    ordered_scores = {
        name: profile.scores[name] for name in CRITERION_WEIGHTS if name in profile.scores
    }
    available_weight = sum(CRITERION_WEIGHTS[name] for name in ordered_scores)
    if not ordered_scores or available_weight <= 0:
        return ChannelScore(
            profile=profile,
            weighted_score=0.0,
            criterion_scores={},
            confidence="low",
            verified=profile.verified,
            verification_tier=profile.verification_tier,
            classification=classify_channel(profile),
            missing_criteria=missing,
            evidence_coverage=0.0,
        )

    total = sum(
        ordered_scores[name].score * CRITERION_WEIGHTS[name] for name in ordered_scores
    ) / available_weight
    confidence = min(
        (evidence.confidence for evidence in ordered_scores.values()),
        key=lambda value: CONFIDENCE_RANK[value],
    )
    return ChannelScore(
        profile=profile,
        weighted_score=round(total, 2),
        criterion_scores=ordered_scores,
        confidence=confidence,
        verified=profile.verified,
        verification_tier=profile.verification_tier,
        classification=classify_channel(profile),
        missing_criteria=missing,
        evidence_coverage=round(available_weight, 2),
    )


def rank_channels(
    profiles: Iterable[ChannelProfile],
    *,
    verified_only: bool = False,
    include_excluded: bool = False,
) -> list[ChannelScore]:
    """Score and rank channels; verified and provisional ranks stay separate."""
    scored: list[ChannelScore] = []
    for profile in profiles:
        if profile.verification_status == "excluded" and not include_excluded:
            continue
        if verified_only and not profile.verified:
            continue
        scored.append(score_channel(profile))

    scored.sort(key=lambda item: (-item.weighted_score, item.profile.channel_name.casefold()))
    ranked: list[ChannelScore] = []
    verified_position = 0
    for position, item in enumerate(scored, start=1):
        if item.verified:
            verified_position += 1
            item = replace(item, rank=position, verified_rank=verified_position)
        else:
            item = replace(item, rank=position, verified_rank=None)
        ranked.append(item)
    return ranked


def detect_duplicate_channels(profiles: Sequence[ChannelProfile]) -> list[DuplicateGroup]:
    """Find likely duplicate registry rows without automatically merging them."""
    groups: list[DuplicateGroup] = []
    seen: set[tuple[str, frozenset[str]]] = set()

    def add(key: str, reason: str, members: Sequence[ChannelProfile]) -> None:
        candidate_keys = tuple(sorted({member.candidate_key for member in members}))
        signature = (reason, frozenset(candidate_keys))
        if len(candidate_keys) < 2 or signature in seen:
            return
        seen.add(signature)
        groups.append(DuplicateGroup(
            key=key,
            reason=reason,
            candidate_keys=candidate_keys,
            channel_names=tuple(sorted({member.channel_name for member in members})),
        ))

    by_channel_id: dict[str, list[ChannelProfile]] = {}
    by_url: dict[str, list[ChannelProfile]] = {}
    by_name: dict[str, list[ChannelProfile]] = {}
    for profile in profiles:
        if profile.channel_id.strip():
            by_channel_id.setdefault(profile.channel_id.strip(), []).append(profile)
        normalized_url = _normalize_url(profile.official_channel_url)
        if normalized_url:
            by_url.setdefault(normalized_url, []).append(profile)
        normalized_name = _normalize_name(profile.channel_name)
        if normalized_name:
            by_name.setdefault(normalized_name, []).append(profile)

    for channel_id, members in by_channel_id.items():
        add(f"channel_id:{channel_id}", "same_channel_id", members)
    for url, members in by_url.items():
        add(f"url:{url}", "same_official_url", members)
    for name, members in by_name.items():
        add(f"name:{name}", "same_normalized_name", members)
    return sorted(groups, key=lambda group: (group.reason, group.key))


def analyze_gaps(scores: Sequence[ChannelScore], *, target: int = 50) -> dict[str, Any]:
    """Summarize coverage and evidence gaps for the current registry."""
    active = [item for item in scores if item.profile.verification_status != "excluded"]
    verified = [item for item in active if item.verified]
    by_classification = Counter(item.classification for item in active)
    by_source_type = Counter(item.profile.source_type for item in active)
    by_country = Counter((item.profile.organization_country or "unknown").strip() for item in active)
    by_tier = Counter(item.verification_tier for item in active)

    verified_egyptian = [item for item in verified if item.classification == "egyptian"]
    verified_local = [
        item for item in verified
        if item.profile.source_type in {"regional_or_local_source", "independent_journalist", "independent_creator"}
    ]
    verified_upper_egypt = [
        item for item in verified
        if "upper egypt" in (item.profile.geographic_coverage or "").casefold()
        or "صعيد" in (item.profile.geographic_coverage or "")
    ]
    verified_alexandria = [
        item for item in verified
        if "alexandria" in (item.profile.geographic_coverage or "").casefold()
        or "الإسكندرية" in (item.profile.geographic_coverage or "")
    ]
    verified_business = [
        item for item in verified
        if any(topic in " ".join(item.profile.editorial_topics).casefold() for topic in ("business", "economy", "اقتصاد", "بورصة"))
    ]
    transcript_observed = [
        item for item in active
        if (item.profile.criterion("transcript_availability") or CriterionEvidence(0, "none")).score > 0
    ]

    gaps: list[dict[str, str]] = []
    if len(verified) < target:
        gaps.append({
            "code": "identity_verification_gap",
            "severity": "high",
            "description": f"Only {len(verified)} of {len(active)} candidates have a publisher-linked or reviewed identity; {target - len(verified)} more verified channels are needed for a Top {target}.",
        })
    if len(verified_egyptian) < 10:
        gaps.append({
            "code": "egyptian_verified_depth",
            "severity": "high",
            "description": f"Only {len(verified_egyptian)} verified Egyptian channels; the shortlist is thin for a national monitoring roster.",
        })
    if not verified_local:
        gaps.append({
            "code": "local_and_independent_gap",
            "severity": "high",
            "description": "No verified local-news or independent-journalist channel is present; the Alexandria and Upper Egypt rows are still research leads.",
        })
    if not verified_upper_egypt:
        gaps.append({
            "code": "upper_egypt_gap",
            "severity": "medium",
            "description": "No verified channel with explicit Upper Egypt coverage.",
        })
    if not verified_alexandria:
        gaps.append({
            "code": "alexandria_gap",
            "severity": "medium",
            "description": "No verified channel with explicit Alexandria coverage.",
        })
    if not verified_business:
        gaps.append({
            "code": "business_specialist_gap",
            "severity": "medium",
            "description": "No verified business/economy specialist channel.",
        })
    if not transcript_observed:
        gaps.append({
            "code": "transcript_evidence_gap",
            "severity": "high",
            "description": "No channel has a recorded publisher or YouTube caption observation; transcript availability is unmeasured for the whole registry.",
        })

    return {
        "target": target,
        "total_candidates": len(active),
        "verified_candidates": len(verified),
        "provisional_candidates": len(active) - len(verified),
        "by_classification": dict(sorted(by_classification.items())),
        "by_source_type": dict(sorted(by_source_type.items())),
        "by_country": dict(sorted(by_country.items(), key=lambda item: (-item[1], item[0]))),
        "by_verification_tier": dict(sorted(by_tier.items())),
        "gaps": gaps,
    }


def build_report(scores: Sequence[ChannelScore], *, target: int = 50) -> dict[str, Any]:
    """Serializable report for the CLI, API, and dashboard."""
    return {
        "generated_at": None,
        "target": target,
        "total_candidates": len(scores),
        "verified_candidates": sum(1 for item in scores if item.verified),
        "weights": CRITERION_WEIGHTS,
        "channels": [item.as_dict() for item in scores],
        "gaps": analyze_gaps(scores, target=target),
    }
