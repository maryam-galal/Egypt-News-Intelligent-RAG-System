"""Distinguish institutional addresses from governorate news filters.

A question such as ``ما موقف سفارة فلسطين بالقاهرة ...؟`` mentions Cairo only as
the location of an institution. Treating that mention as a governorate filter
silently narrows retrieval to Cairo newspaper stories. This module detects such
mentions so the router and retriever can keep genuine local-news filters such as
``أخبار القاهرة`` while ignoring institutional addresses.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from src.llm_analyzer import EGYPT_GOVERNORATES, _normalize_arabic_for_match

# Institution cues that commonly precede an address. The list is intentionally
# conservative: it only suppresses a location when the location directly follows
# one of these cues, and only when every mention of that governorate is
# institutional.
INSTITUTION_WORDS = (
    "سفاره", "سفارة", "قنصليه", "قنصلية", "سفير", "مندوبيه", "مندوبية",
    "بعثه", "بعثة", "جامعه الدول العربيه", "جامعة الدول العربية",
    "مجلس", "وزاره", "وزارة", "هيئه", "هيئة", "نقابه", "نقابة",
    "اتحاد", "غرفه", "غرفة", "بنك", "مؤسسه", "مؤسسة", "معهد", "مركز",
    "شركه", "شركة", "هيئه عامه", "هيئة عامة", "الامم المتحده", "الأمم المتحدة",
    "جامعه", "جامعة", "مطار", "ميناء", "معرض", "مهرجان", "بورصه", "بورصة",
    "مستشفي", "مستشفى", "محكمه", "محكمة", "نيابه", "نيابة", "نادي",
    "اكاديميه", "أكاديمية", "طريق", "محور", "استاد", "مسرح", "دار اوبرا",
)

# Institutions that directly take a place name in a genitive (إضافة) construct
# without a preposition, e.g. "جامعة القاهرة", "مطار القاهرة", "ميناء الإسكندرية".
_GENITIVE_INSTITUTION_WORDS = tuple(
    _normalize_arabic_for_match(w)
    for w in (
        "جامعه", "مطار", "ميناء", "معرض", "مهرجان", "بورصه", "نادي",
        "اكاديميه", "محكمه", "نيابه", "مستشفي", "استاد", "سفاره", "قنصليه",
        "بنك", "معهد", "دار اوبرا", "محور", "طريق",
    )
)

_NORMALIZED_INSTITUTION_WORDS = tuple(
    _normalize_arabic_for_match(word) for word in INSTITUTION_WORDS
)
_CONTEXT_WINDOW = 80
_CLAUSE_BOUNDARY_RE = re.compile(
    r"[،,.;:!?]|\s+ثم\s+|\s+لكن\s+|\s+أما\s+|\s+اما\s+"
)
# A governorate next to an institution is only an address when it is connected
# by an address preposition. A topic cue such as "أخبار" or "حريق" means the
# governorate is the subject of the news, not the institution's address.
_ADDRESS_PREPOSITION_RE = re.compile(
    r"(?:^|\s)(?:في|فى|داخل|أمام|امام|مقر|نطاق|بـ|ب)\s*$"
)
_TOPIC_CUES = (
    "اخبار", "أخبار", "خبر", "حريق", "حادث", "انفجار", "مقتل", "وفاه",
    "وفاة", "اصابه", "إصابة", "سرقه", "سرقة", "جريمه", "جريمة", "ازمه",
    "أزمة", "اضراب", "إضراب", "مظاهره", "مظاهرة", "اشتباك", "هجوم", "قصف",
    "ازاله", "إزالة", "خطه", "خطة", "مشروع", "افتتاح", "تطوير",
)
_NORMALIZED_TOPIC_CUES = tuple(
    _normalize_arabic_for_match(word) for word in _TOPIC_CUES
)


def _alias_pattern(alias: str) -> str:
    """Match a governorate alias with optional conjunction/preposition/article."""
    core = re.sub(r"^ال", "", alias)
    return rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(core)}(?![\w])"


def _mentions(norm_text: str, governorate: str) -> list[int]:
    aliases = {
        _normalize_arabic_for_match(governorate),
        re.sub(r"^ال", "", _normalize_arabic_for_match(governorate)),
    }
    positions: list[int] = []
    for alias in aliases:
        if not alias:
            continue
        positions.extend(match.start() for match in re.finditer(_alias_pattern(alias), norm_text))
    return sorted(set(positions))


def _is_institutional_context(norm_text: str, position: int) -> bool:
    window = norm_text[max(0, position - _CONTEXT_WINDOW):position]
    # Only the current clause matters.
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(window))
    if boundaries:
        window = window[boundaries[-1].end():]
    if not any(word and word in window for word in _NORMALIZED_INSTITUTION_WORDS):
        return False
    # Direct genitive institution construct immediately before the place name
    # (e.g. "جامعة القاهرة", "مطار القاهرة", "ميناء الإسكندرية", "نادي الإسماعيلي").
    immediate_before = window.rstrip()
    immediate_words = immediate_before.split()
    if immediate_words:
        last_word = re.sub(r"^(?:[وفبلك])?(?:ال)?", "", immediate_words[-1])
        if last_word in _GENITIVE_INSTITUTION_WORDS:
            return True
    # "أخبار وزارة الصحة في القاهرة" and "وزارة الصحة تتابع أخبار القاهرة"
    # mention Cairo as the news subject, not as an institutional address.
    if any(cue and cue in window for cue in _NORMALIZED_TOPIC_CUES):
        return False
    # Require an actual address construction: "بالقاهرة", "في القاهرة",
    # "داخل القاهرة", etc. This keeps "مجلس الوزراء يوافق على خطة القاهرة"
    # as a genuine Cairo topic.
    preceding = norm_text[max(0, position - 8):position]
    attached_preposition = norm_text[position:position + 1] in {"ب", "ل"}
    return attached_preposition or bool(_ADDRESS_PREPOSITION_RE.search(preceding))


def is_institutional_place_mention(norm_text: str, place_name: str) -> bool:
    """Return True when every mention of ``place_name`` (city or governorate) is institutional."""
    text = _normalize_arabic_for_match(norm_text)
    positions = _mentions(text, place_name)
    return bool(positions) and all(_is_institutional_context(text, pos) for pos in positions)


def institutional_governorates(
    norm_text: str,
    governorates: Iterable[str] = EGYPT_GOVERNORATES,
) -> set[str]:
    """Return governorates mentioned *only* as an institution's address.

    If a governorate is mentioned both institutionally and as a news topic
    (``سفارة فلسطين بالقاهرة ... وأخبار القاهرة``), it is not returned and the
    normal governorate filter remains active.
    """
    text = _normalize_arabic_for_match(norm_text)
    result: set[str] = set()
    for governorate in governorates:
        positions = _mentions(text, governorate)
        if positions and all(_is_institutional_context(text, pos) for pos in positions):
            result.add(governorate)
    return result


def strip_institutional_governorates(norm_text: str, detected: Iterable[str]) -> list[str]:
    """Filter a detected-governorate list, preserving order."""
    institutional = institutional_governorates(norm_text)
    return [governorate for governorate in detected if governorate not in institutional]


# Matches a yes/no geographic-verification clause asking whether a subject is
# located in a hypothesized place (e.g. "وهل يقع في أسوان؟", "هل تقع X في سوهاج؟").
# That hypothesized place must NOT become a hard SQL governorate filter or a
# mandatory location-coverage requirement, otherwise real articles about the
# subject (located elsewhere) are filtered out before the chatbot can refute the
# false premise from evidence.
_LOCATION_VERIFICATION_PLACE_RE = re.compile(
    r"(?:^|[؟?!،,\s])(?:و|ف)?هل\s+"
    r"(?:[^؟?!،,]{0,60}?\s+)?"
    r"(?:يقع|تقع|موجود|موجوده|موجودة|كائن|كائنه|كائنة)\s+"
    r"(?:في|فى)\s+"
    r"(?:(?:محافظه|محافظة|مدينه|مدينة|منطقه|منطقة)\s+)?"
    r"([^\s؟?!،,]+)"
)


def location_verification_places(text: str) -> set[str]:
    """Return normalized place tokens that appear *only* inside a yes/no
    location-verification clause (e.g. 'هل يقع في أسوان؟')."""
    raw = str(text or "")
    norm = _normalize_arabic_for_match(raw)
    if not norm:
        return set()
    places: set[str] = set()
    for match in _LOCATION_VERIFICATION_PLACE_RE.finditer(norm):
        token = re.sub(r"^(?:[وفبك])?(?:ال|لل)", "", match.group(1).strip("؟?،,.:;!\"'()[]"))
        if len(token) >= 2:
            # Verify the token is not also asserted as a location outside the
            # verification clause itself.
            outside = _LOCATION_VERIFICATION_PLACE_RE.sub(" ", norm)
            if not re.search(rf"(?<![\w])(?:[وفبك])?(?:ال|لل)?{re.escape(token)}(?![\w])", outside):
                places.add(token)
    return places


def location_verification_governorates(
    norm_text: str,
    governorates: Iterable[str] = EGYPT_GOVERNORATES,
) -> set[str]:
    """Return governorates mentioned *only* as a yes/no location-verification hypothesis."""
    hyp_places = location_verification_places(norm_text)
    if not hyp_places:
        return set()
    result: set[str] = set()
    for governorate in governorates:
        gov_stem = re.sub(r"^(?:ال)", "", _normalize_arabic_for_match(governorate))
        if gov_stem in hyp_places or _normalize_arabic_for_match(governorate) in hyp_places:
            result.add(governorate)
    return result
