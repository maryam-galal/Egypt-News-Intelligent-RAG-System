"""Fast-Path & LLM-Assisted Query Router & Intent Classifier for Egypt News Intelligence.

Implements a production-grade, two-stage query parsing architecture:
1. Fast-Path (pure Python regex + dictionaries): 0ms latency for chitchat, counts, high-impact, and governorate/city filters.
2. Multi-turn context carry-over: Inherits filters (governorate, category, topic) across short follow-up queries (e.g. 'وإمبارح؟').
3. LLM Router fallback (Qwen / local SLM with temperature=0): Constrained JSON parser for complex/ambiguous queries.
4. Safe fallback: Returns default news_search if LLM output is malformed or times out.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from src.arabic_query import (
    DOMAIN_CATEGORY,
    FORMAL_INVALID_REPLY,
    NEWS_DOMAIN_KEYWORDS,
    base_token,
    classify_news_domain,
    detect_and_convert_english_keyboard_arabic,
    is_broad_domain_request,
    is_gold_price_question,
    is_hard_invalid_input,
    meaningful_query_tokens,
    normalize_query_text,
    tokenize_query,
    understand_query,
)
from src.llm_analyzer import EGYPT_GOVERNORATES, _normalize_arabic_for_match
from src.location_reference import (
    institutional_governorates,
    location_verification_governorates,
)
from src.rag_engine import (
    _CATEGORY_SYNONYMS,
    _EGYPT_CITIES_TO_GOV,
    _GENERIC_QUERY_MODIFIERS,
    _KNOWN_SOURCES,
    _TOPIC_KEYWORDS,
    _detect_all_governorates_from_text,
    _detect_category_from_text,
    _detect_source_from_text,
    _detect_topic_stem,
    _is_city_mentioned_in_text,
    _extract_query_tokens,
    _extract_target_date_from_question,
    _extract_timeframe_days_and_date,
    _is_comparison_count_question,
    _is_count_or_stats_question,
    _is_general_top_news_question,
    get_rag_llm_config,
)

logger = logging.getLogger("egypt_news_query_router")
CAIRO_TZ = ZoneInfo("Africa/Cairo")

_DOMAIN_QUERY_BASES = {
    base_token(keyword)
    for keywords in NEWS_DOMAIN_KEYWORDS.values()
    for keyword in keywords
}
_DOMAIN_FOLLOWUP_FILLERS = {
    "ماذا", "ما", "وماذا", "وما", "وايه", "فما", "فماذا",
    "ايه", "عن", "في", "فى", "من", "علي", "الى", "هو",
    "هي", "هم", "هما", "طب", "طيب", "بس", "كمان", "ايضا", "نفس",
    "الملخص", "ملخص", "الموجز", "موجز", "عايز", "عايزه", "عاوز",
    "عاوزه", "اريد", "أريد", "قولي", "اعرض", "هات", "مصر",
    "المصريه", "المصري", "اليوم", "النهارده", "الان", "حاليا",
    "و", "ف", "ب", "ل", "ك",
}


_CURRENT_YEAR_PHRASE_RE = re.compile(
    r"(?:السنه|السنة)\s+(?:ديه|دي|الحاليه|الحالية)|(?:هذا|هذه)\s+العام|العام\s+الحالي"
)


def replace_current_year_phrase(text: str) -> str:
    """Rewrite relative 'this year' phrases to the explicit Cairo calendar year.

    Evidence assessment can only enforce an explicit calendar year, so a
    follow-up such as "نسبة البطالة السنة ديه كام؟" must resolve to 2026 (the
    current year in this deployment) instead of silently searching every year
    or, worse, treating 'السنة ديه' as a literal topic phrase.
    """
    if not text or not _CURRENT_YEAR_PHRASE_RE.search(text):
        return text
    year = datetime.now(CAIRO_TZ).year
    return _CURRENT_YEAR_PHRASE_RE.sub(str(year), text)


def _is_correction_followup(converted: str, history: list[dict[str, str]] | None) -> bool:
    """True for a correction turn ("لا عاوزه أعرف نسبة البطالة السنة ديه كام؟")
    that restates the previous turn's concrete subject and only refines it.

    A genuinely new topic shares no concrete subject stem with the prior user
    turn, so it never inherits stale geography or subject constraints.
    """
    norm_q = normalize_query_text(converted)
    tokens = tokenize_query(norm_q)
    correction_markers = {"اقصد", "قصدي", "اعني"}
    if not tokens or (tokens[0] not in {"لا", "لأ"} and tokens[0] not in correction_markers):
        return False
    user_turns = [
        detect_and_convert_english_keyboard_arabic(str(t.get("content") or ""))
        for t in (history or [])
        if t.get("role") == "user" and str(t.get("content") or "").strip()
    ]
    if not user_turns:
        return False
    current_bases = {
        base_token(tok) for tok in tokens
        if base_token(tok) and not base_token(tok).isdigit()
    } - {"لا", "عاوز", "عاوزه", "عايز", "عايزه", "اعرف", "أعرف", "اريد", "أريد"}
    current_bases -= correction_markers
    if not current_bases:
        return False
    prev_bases = {
        base_token(tok)
        for tok in tokenize_query(normalize_query_text(user_turns[-1]))
        if base_token(tok) and not base_token(tok).isdigit()
    }
    return bool(current_bases & prev_bases)


def _history_domain(history: list[dict[str, str]] | None) -> str | None:
    for turn in reversed(history or []):
        if str(turn.get("role") or "").lower() != "user":
            continue
        domain = classify_news_domain(str(turn.get("content") or ""))
        if domain:
            return domain
    return None


def _is_domain_only_followup(query: str, domain: str | None) -> bool:
    if not domain:
        return False
    bases = [base_token(token) for token in tokenize_query(normalize_query_text(query))]
    content = [
        base for base in bases
        if base
        and base not in _DOMAIN_QUERY_BASES
        and base not in _DOMAIN_FOLLOWUP_FILLERS
        and not base.isdigit()
    ]
    return not content

_BARE_PRESIDENT_QUESTION_RE = re.compile(
    r"^(?:من|مين)\s+(?:هو\s+)?(?:ال)?رئيس\s*[؟?]?$"
)

CHITCHAT_STARTERS = (
    "عاوز", "عايز", "عايزه", "عاوزه", "اريد", "أريد", "ودى", "ودي",
    "ازيك", "ازيكم", "إزيك", "السلام عليكم", "سلام عليكم", "صباح الخير", "مساء الخير",
    "مرحبا", "مرحبا بك", "هاي", "أهلا", "اهلا", "شكرا", "شكرا لك", "تسلم", "تسلم ايدك",
    "من انت", "مين انت", "عرف نفسك", "مين صممك", "يا شات بوت", "شات بوت",
    "تمام", "اوك", "اوكي", "ماشى", "ماشي", "طيب",
)

HIGH_IMPACT_TRIGGERS = (
    "اهم الاخبار", "أهم الأخبار", "اهم خبر", "أهم خبر", "ابرز الاخبار", "أبرز الأخبار",
    "التريند", "تريند", "ترند", "الترند", "تريندات", "التريندات",
    "الاحداث الكبرى", "الأحداث الكبرى", "اخبار عاجله", "أخبار عاجلة", "عاجل",
    "اهم الاحداث", "أهم الأحداث", "ابرز الاحداث", "أبرز الأحداث",
    "ابرز ما حدث", "أبرز ما حدث", "اهم ما حدث", "أهم ما حدث",
    "ملخص الاخبار", "ملخص الأخبار", "ملخص الاحداث", "ملخص الأحداث",
    "حصاد الاسبوع", "حصاد الأسبوع", "حصاد اليوم", "موجز الاخبار", "موجز الأخبار",
    "ايه الجديد", "إيه الجديد",
)


@dataclass
class RoutedQuery:
    intent: str  # 'chitchat' | 'high_impact' | 'count_stats' | 'comparison' | 'news_search'
    original_query: str
    governorate: str | None = None
    city: str | None = None
    category: str | None = None
    topic: str | None = None
    topic_stem: str | None = None
    source_name: str | None = None
    timeframe_days: int | None = None
    target_date: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    date_basis: str = "published_at"
    is_count: bool = False
    is_comparative: bool = False
    govs_comparison: list[str] = field(default_factory=list)
    chitchat_reply: str | None = None
    domain: str | None = None
    broad_domain: bool = False
    requested_source_type: str = "any"
    media_subintent: str = "general"
    channel_or_publisher: str | None = None
    confidence_source: str = "fast_path"  # 'fast_path' | 'llm' | 'fallback'


def _resolve_temporal_filter(query: str, *, today: date | None = None) -> dict[str, str | None]:
    """Resolve date intent in Cairo local time; date_to is inclusive."""
    current = today or datetime.now(CAIRO_TZ).date()
    text = query.strip().lower()
    basis = "event_date" if re.search(r"event date|date of the event|\u062a\u0627\u0631\u064a\u062e \u0627\u0644\u062d\u062f\u062b", text) else "discussion_date" if re.search(r"discussion date|date discussed|\u062a\u0627\u0631\u064a\u062e \u0645\u0646\u0627\u0642\u0634\u0629|\u062a\u0627\u0631\u064a\u062e \u0627\u0644\u062d\u062f\u064a\u062b", text) else "published_at"
    def one(d: date) -> dict[str, str | None]:
        return {"target_date": d.isoformat(), "date_from": d.isoformat(), "date_to": d.isoformat(), "date_basis": basis}
    scrubbed_today_text = re.sub(
        r"(?:اليوم\s+السابع|المصري\s+اليوم|اخبار\s+اليوم|سوق\s+اليوم\s+الواحد|اليوم\s+الواحد|اليوم\s+العالمي)",
        " ",
        text,
    )
    if re.search(r"\btoday\b|\u0627\u0644\u064a\u0648\u0645", scrubbed_today_text):
        return one(current)
    if re.search(r"\byesterday\b|\u0623\u0645\u0633|\u0627\u0645\u0633", text):
        return one(current - timedelta(days=1))
    span = re.search(r"\blast\s+(7|30)\s+days\b|\u0622\u062e\u0631\s+(7|30)\s+\u0623\u064a\u0627\u0645", text)
    if span:
        n = int(next(g for g in span.groups() if g))
        return {"target_date": None, "date_from": (current - timedelta(days=n-1)).isoformat(), "date_to": current.isoformat(), "date_basis": basis}
    date_range = re.search(r"(\d{4}-\d{2}-\d{2})\s*(?:to|through|\.\.|\u0625\u0644\u0649|\u062d\u062a\u0649)\s*(\d{4}-\d{2}-\d{2})", text)
    if date_range:
        start, end = date.fromisoformat(date_range.group(1)), date.fromisoformat(date_range.group(2))
        if end < start:
            start, end = end, start
        return {"target_date": None, "date_from": start.isoformat(), "date_to": end.isoformat(), "date_basis": basis}
    specific = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if specific:
        return one(date.fromisoformat(specific.group(1)))
    return {"target_date": None, "date_from": None, "date_to": None, "date_basis": basis}


def _detect_city_from_text(norm_q: str) -> tuple[str | None, str | None]:
    """Detect city and its canonical governorate from text with disambiguation guards."""
    for city_name, gov_name in _EGYPT_CITIES_TO_GOV.items():
        if _is_city_mentioned_in_text(city_name, norm_q):
            return city_name, gov_name
    return None, None


_FOLLOWUP_PRONOUN_OR_DETAIL_RE = re.compile(
    r"(?:^|\s)(?:ليه|لماذا|متي|امتي|فين|اين|مين|من|ازاي|كيف|"
    r"ذلك|هذا|هذه|عنه|عنها|عنهم|فيه|فيها|الامر|الموضوع|التفاصيل|تفاصيل|"
    r"الاسباب|اسباب|النتيجه|نتيجه|المزيد|اكثر|جديده|جديد)(?:$|\s)"
)
_FOLLOWUP_DATE_ONLY_WORDS = frozenset({
    "امبارح", "انبارح", "النبارح", "البارح", "امس", "اليوم", "النهارده",
    "الاسبوع", "الماضي", "الشهر", "اول", "يومين",
    "غدا", "غداً", "بكره", "بكره",
})

# Gold-price follow-ups are elliptical: the commodity is established in the
# previous turn and the user only changes the carat, asks "بكام؟", or shifts the
# date.  These cues are deliberately topic-specific and do not widen unrelated
# short questions.
_GOLD_CUES = ("ذهب", "دهب")
_GOLD_CARAT_RE = re.compile(
    r"(?:^|\s)(?:و|ف|طب|طيب)?\s*(?:ال)?عيار\s*(18|21|22|24)(?=\s|$|\؟|\?)"
)
_GOLD_PRICE_WORDS = ("سعر", "اسعار", "بكام", "بكم", "كام", "سعره", "سعرها", "جرام", "جنيه")
_GOLD_DATE_WORDS = (
    "الاسبوع الماضي", "الشهر الماضي", "اول امبارح", "اول امس",
    "اليوم", "النهارده", "امس", "امبارح", "غدا", "بكره", "الاسبوع", "الشهر",
)
# Every token in an elliptical gold continuation must belong to the established
# gold/price/date context.  A new topic that merely contains a date word (for
# example "ما أخبار أسوان اليوم؟" after a gold question) must never be rewritten
# into a gold-price query.
_GOLD_FOLLOWUP_ALLOWED_TOKENS = frozenset({
    "و", "ف", "طب", "طيب", "ما", "ماذا", "ايه", "إيه", "عن", "في", "فى",
    "من", "هذا", "هذه", "هو", "هي",
    "اليوم", "النهارده", "النهاردة", "امس", "أمس", "امبارح", "إمبارح",
    "غدا", "غداً", "بكره", "بكرة", "الاسبوع", "الأسبوع", "الشهر", "الماضي",
    "ذهب", "الذهب", "دهب", "الدهب", "عيار", "العيار",
    "جرام", "الجرام", "جنيه", "الجنيه",
    "سعر", "السعر", "اسعار", "الاسعار", "أسعار", "بكام", "بكم", "كام",
    "سعره", "سعرها", "18", "21", "22", "24",
})
_GOLD_UNRELATED_WORDS = (
    "فضه", "دولار", "يورو", "ريال", "دينار", "دقيق", "ارز", "سكر",
    "بنزين", "سولار", "رياضه", "سياسه", "اقتصاد", "اسهم", "بورصه",
)


def _is_gold_price_followup(query: str, prev_user: str) -> bool:
    """True for a short carat/price/date continuation after a gold question."""
    prev_norm = normalize_query_text(prev_user)
    if not any(cue in prev_norm for cue in _GOLD_CUES):
        return False
    norm_q = normalize_query_text(query)
    tokens = tokenize_query(norm_q)
    if not tokens or len(tokens) > 7:
        return False
    if any(word in norm_q for word in _GOLD_UNRELATED_WORDS):
        return False
    # Reject any turn that introduces new content (a place, an event, a verb).
    # Elliptical gold follow-ups contain only gold/price/date vocabulary.
    stripped_tokens = [
        re.sub(r"^(?:و|ف)", "", token).strip("؟?!،,")
        for token in tokens
    ]
    if any(token and token not in _GOLD_FOLLOWUP_ALLOWED_TOKENS for token in stripped_tokens):
        return False
    has_carat = bool(_GOLD_CARAT_RE.search(norm_q))
    has_price_word = any(word in norm_q for word in _GOLD_PRICE_WORDS)
    has_date_word = any(word in norm_q for word in _GOLD_DATE_WORDS)
    # A complete new gold question is not a dependent follow-up.  Unit words
    # such as "جنيه"/"جرام" alone are not explicit price words.
    has_explicit_price = any(
        word in norm_q for word in ("سعر", "اسعار", "بكام", "بكم", "كام", "سعره", "سعرها")
    )
    if any(cue in norm_q for cue in _GOLD_CUES) and has_explicit_price:
        return False
    return bool(has_carat or has_price_word or has_date_word)


def _resolve_gold_price_followup(query: str, prev_user: str) -> str:
    """Rewrite an elliptical gold follow-up into a standalone gold-price question."""
    norm_q = normalize_query_text(query)
    carat_match = _GOLD_CARAT_RE.search(norm_q)
    date_phrase = next((word for word in _GOLD_DATE_WORDS if word in norm_q), "اليوم")
    if carat_match:
        return f"سعر الذهب عيار {carat_match.group(1)} {date_phrase}".strip()
    if any(word in norm_q for word in ("جنيه", "جرام")):
        unit = "الجنيه الذهب" if "جنيه" in norm_q else "جرام الذهب"
        return f"سعر {unit} {date_phrase}".strip()
    if any(word in norm_q for word in _GOLD_PRICE_WORDS):
        return f"سعر الذهب {date_phrase}".strip()
    # Date-only continuation: keep the prior gold question and swap the date.
    prev_without_date = prev_user
    for word in ("اليوم", "النهارده", "امس", "أمس", "امبارح", "غدا", "بكره", "الاسبوع الماضي", "الشهر الماضي"):
        prev_without_date = prev_without_date.replace(word, " ")
    prev_without_date = re.sub(r"\s+", " ", prev_without_date).strip(" ؟?!،,")
    return f"{prev_without_date or 'سعر الذهب'} {date_phrase}".strip()


def _strip_governorates_and_dates(text: str) -> str:
    """Remove governorate/city/relative-date phrases when carrying a prior topic into a shifted follow-up."""
    cleaned = str(text or "")
    for gov in EGYPT_GOVERNORATES:
        core = re.sub(r"^ال", "", gov)
        cleaned = re.sub(rf"(?<![\w\u0621-\u064A])(?:في\s+|عن\s+|بـ?|لـ?)?(?:ال)?{re.escape(core)}(?![\w\u0621-\u064A])", " ", cleaned)
    cleaned = re.sub(
        r"\b(?:اليوم|النهارده|النهاردة|امس|أمس|امبارح|إمبارح|انبارح|اول امبارح|أول إمبارح|الاسبوع الماضي|الأسبوع الماضي|الشهر الماضي|هذا الاسبوع|هذا الشهر)\b",
        " ",
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip(" ؟?!،,")


_ANAPHORIC_FOLLOWUP_RE = re.compile(
    r"(?:^|\s)(?:و|ف|ب|ل)?("
    r"سعر|اسعار|أسعار|اخبار|أخبار|تطورات|تفاصيل|نتائج|موقف|مواعيد|اسباب|أسباب|علاج|مصير|قرار|وضع|اوضاع|أوضاع|احوال|أحوال"
    r"|حالت|نتيجت|قيمت|قصت|ازمت|أزمت|قضيت|نسبت|حقيقت|نهايت|تغطيت|مبارات|بطولت|علاقت"
    r")(?:ه|ها|هم)(?:$|\s)"
)
_FEMININE_CONSTRUCT_TO_NOUN = {
    "حالت": "حالة",
    "نتيجت": "نتيجة",
    "قيمت": "قيمة",
    "قصت": "قصة",
    "ازمت": "أزمة",
    "أزمت": "أزمة",
    "قضيت": "قضية",
    "نسبت": "نسبة",
    "حقيقت": "حقيقة",
    "نهايت": "نهاية",
    "تغطيت": "تغطية",
    "مبارات": "مباراة",
    "بطولت": "بطولة",
    "علاقت": "علاقة",
}


# Definite-article anaphoric nouns referring back to an event/entity established
# in an earlier turn (e.g. "وما أسباب الحادث؟", "وما تفاصيل الواقعة؟", "ما نتيجة المباراة؟").
_DEFINITE_ANAPHORIC_NOUNS_RE = re.compile(
    r"(?:^|\s)(?:و|ف|ب|ل)?(?:"
    r"الحادث|الحادثه|الحريق|الواقعه|الازمه|القضيه|المباراه|اللقاء|القرار|"
    r"المشروع|الاتفاق|الهجوم|الانهيار|الانفجار|الاضراب|الحدث|القصه|الاجتماع"
    r")(?:$|\s)"
)
# Elliptical follow-up aspect/institution cues that depend on an active prior topic
# when asked with a continuation starter ("وهل هناك تحقيقات من النيابة؟", "وكم عدد الضحايا؟")
# and without introducing a new location or unrelated named entity.
_ELLIPTICAL_FOLLOWUP_STARTER_RE = re.compile(
    r"^(?:و|ف)?(?:هل|ما|ماذا|كم|كام|كيف|ازاي|اين|فين|متي|امتي|لماذا|ليه|طب|طيب)\b"
)
_ELLIPTICAL_FOLLOWUP_ASPECTS = frozenset({
    "تحقيق", "تحقيقات", "نيابه", "شرطه", "داخليه", "قضاء", "محكمه", "محاكمه",
    "ضحايا", "مصاب", "مصابين", "وفيات", "خسائر", "اضرار", "تعويض", "تعويضات",
    "قبض", "ضبط", "متهم", "متهمين", "اعتقال", "اعتقالات", "حبس", "عقوبه", "عقوبات",
    "اسباب", "سبب", "ملابسات", "تفاصيل", "نتائج", "نتيجه", "تطورات", "مستجدات",
    "قرارات", "اجراءات", "تداعيات", "ردود", "موقف", "بيان", "تصريحات", "شهادات",
    "اهداف", "فائز", "حكم", "تشكيل", "مصابون", "قتلي", "جرحي", "انقاذ",
    "عدد", "اعداد", "اجمالي", "متوفين", "متوفي", "جثامين", "اسماء", "هويه",
    "هناك", "يوجد", "توجد", "جديد", "جديده", "اخر", "اخري",
})


def _is_definite_or_elliptical_followup(
    converted: str,
    norm_q: str,
    tokens: list[str],
    meaningful: list[str],
) -> bool:
    """True for definite-article anaphoric ('وما أسباب الحادث؟') or elliptical
    continuation ('وهل هناك تحقيقات من النيابة؟') follow-ups that carry no new
    place or standalone topic."""
    if not tokens or len(tokens) > 7:
        return False
    # Never hijack a turn that explicitly introduces a governorate/city.
    if _detect_all_governorates_from_text(_normalize_arabic_for_match(converted)):
        return False
    city, _ = _detect_city_from_text(_normalize_arabic_for_match(converted))
    if city:
        return False
    meaningful_bases = {base_token(t) for t in meaningful if base_token(t)}
    # A. Definite-article anaphoric event noun ("وما أسباب الحادث؟", "ما تفاصيل الواقعة؟")
    if _DEFINITE_ANAPHORIC_NOUNS_RE.search(norm_q) and len(tokens) <= 6:
        # Reject if the user named a new distinct entity alongside the event noun
        # (e.g. "ما أسباب حادث قطار الصعيد؟" -> "قطار", "صعيد" are not aspect words).
        non_aspect = [
            b for b in meaningful_bases
            if b not in _ELLIPTICAL_FOLLOWUP_ASPECTS
            and b not in {
                "حادث", "حادثه", "حريق", "واقعه", "ازمه", "قضيه", "مباراه",
                "لقاء", "قرار", "مشروع", "اتفاق", "هجوم", "انهيار", "انفجار",
                "اضراب", "حدث", "قصه", "اجتماع",
            }
        ]
        if not non_aspect:
            return True
    # B. Continuation interrogative + purely follow-up aspect/institution tokens
    # ("وهل هناك تحقيقات من النيابة؟", "وكم عدد الضحايا؟", "وما الإجراءات المتخذة؟")
    if (
        len(tokens) <= 6
        and _ELLIPTICAL_FOLLOWUP_STARTER_RE.search(norm_q)
        and (norm_q.startswith(("و", "ف", "طب", "طيب")) or "هناك" in tokens)
        and meaningful_bases
        and all(b in _ELLIPTICAL_FOLLOWUP_ASPECTS for b in meaningful_bases)
    ):
        return True
    return False


_DUAL_COMPARISON_FOLLOWUP_RE = re.compile(
    r"(?:^|\s)(?:قارن|مقارنه|مقارنة|الفرق|فرق|ايهما|أيهما)\s+(?:بينهما|بينهم|ما\s*بينهما|ما\s*بينهم|فيهما|منهما)(?:$|\s)"
    r"|^(?:و|ف|طب\s*|طيب\s*)?(?:قارن|مقارنه|مقارنة)(?:\s+بين(?:هما|هم))?$"
)


def _extract_turn_subject_for_comparison(turn_text: str) -> str:
    cleaned = str(turn_text or "").strip(" ؟?!")
    topic_match = re.search(r"(?:عن|حول|بشأن|بشان)\s+(.+)$", cleaned)
    subj = topic_match.group(1).strip(" ؟?!،,") if topic_match else cleaned
    subj = re.sub(
        r"^(?:و|ف)?(?:ما|ماذا|ايه|إيه|هل|طب|طيب)\s+(?:اخر|آخر|اهم|أهم|ابرز|أبرز|اخبار|أخبار|حاله|حالة|تطورات|تفاصيل)\s*",
        "",
        subj,
    ).strip(" ؟?!،,")
    return subj or cleaned


def is_conversational_followup(query: str, history: list[dict[str, str]] | None) -> bool:
    """Return True only when ``query`` is a dependent follow-up referencing prior turns."""
    if not history:
        return False
    prev_user = next(
        (str(turn.get("content") or "").strip() for turn in reversed(history) if turn.get("role") == "user" and str(turn.get("content") or "").strip()),
        "",
    )
    if not prev_user:
        return False
    converted = detect_and_convert_english_keyboard_arabic(query)
    norm_q = normalize_query_text(converted)
    tokens = tokenize_query(norm_q)
    if _is_correction_followup(converted, history):
        return True
    has_explicit_anaphora = bool(
        _ANAPHORIC_FOLLOWUP_RE.search(norm_q)
        or re.search(
            r"(?:^|\s)(?:بعد\s+ذلك|بعدها|علاقته|علاقتها|علاقتهم|في\s+هذا\s+الامر|القضيه\s+التي|الموضوع\s+الذي)(?:$|\s)",
            norm_q,
        )
    )
    if not tokens or (len(tokens) > 7 and not (has_explicit_anaphora and len(tokens) <= 12)):
        return False
    if _BARE_PRESIDENT_QUESTION_RE.fullmatch(norm_q.strip()):
        return False
    # Gold-price carat/price/date continuation ("وعيار 21؟", "وبكام؟", "وغدا؟")
    if _is_gold_price_followup(converted, prev_user):
        return True
    # 0. Dual-entity comparison follow-up ("قارن بينهما", "ما الفرق بينهما", "مقارنة بينهما")
    if _DUAL_COMPARISON_FOLLOWUP_RE.search(norm_q):
        user_turn_count = sum(
            1 for t in (history or [])
            if t.get("role") == "user" and str(t.get("content") or "").strip()
        )
        if user_turn_count >= 2:
            return True
    # 1. Domain-only follow-up ("وماذا عن الاقتصاد؟", "والرياضة؟")
    # A domain switch is valid after any substantive user turn, even when the
    # previous turn did not itself belong to a classified domain. Compound
    # subjects such as "أسعار الدولار" are specific questions, not overviews.
    domain = classify_news_domain(converted)
    if (
        domain
        and is_broad_domain_request(converted)
        and _is_domain_only_followup(converted, domain)
    ):
        return True
    # 2. Governorate/city-only follow-up ("والجيزة؟", "طب والإسكندرية؟")
    govs = _detect_all_governorates_from_text(_normalize_arabic_for_match(converted))
    meaningful = meaningful_query_tokens(converted)
    if govs and len(meaningful) <= 2 and len(tokens) <= 5:
        gov_bases = {base_token(g) for g in govs}
        gov_fillers = (
            _DOMAIN_FOLLOWUP_FILLERS
            | _FOLLOWUP_DATE_ONLY_WORDS
            | {"اليوم", "النهارده", "النهاردة", "هذا", "هذه"}
        )
        # The turn must be elliptical ("والجيزة؟", "طب والإسكندرية؟").  A full
        # new question that merely names a governorate ("ما أخبار أسوان اليوم؟")
        # is a topic switch, not a request to replace the prior location.
        stripped_gov_tokens = [re.sub(r"^(?:و|ف)", "", t) for t in tokens]
        if (
            all(tok in gov_bases or base_token(tok) in gov_bases for tok in meaningful)
            and all(
                tok in gov_bases
                or base_token(tok) in gov_bases
                or tok in gov_fillers
                for tok in stripped_gov_tokens
                if tok
            )
        ):
            return True
    # 3. Date-only follow-up ("وإمبارح؟", "طب واليوم؟", "الأسبوع الماضي؟")
    stripped_words = [re.sub(r"^(?:طب|طيب|و|ف)", "", t) for t in tokens]
    non_date = [
        t for t in stripped_words
        if t and t not in _FOLLOWUP_DATE_ONLY_WORDS and t not in {"ما", "ماذا", "ايه", "عن", "في", "طب", "طيب", "و", "ف"}
    ]
    if not non_date and any(t in _FOLLOWUP_DATE_ONLY_WORDS for t in stripped_words):
        return True
    # 4. Short pronominal / anaphoric / detail follow-up ("ليه؟", "متى؟", "ماذا عن اسعاره اليوم", "ماذا عن حالته اليوم؟", "وما علاقته بالقضية التي تحدثت عنها الأخبار؟")
    if _ANAPHORIC_FOLLOWUP_RE.search(norm_q) and len(tokens) <= 12:
        return True
    # 5. Definite-article anaphoric or elliptical continuation follow-up
    # ("وما أسباب الحادث؟", "وهل هناك تحقيقات من النيابة؟")
    if _is_definite_or_elliptical_followup(converted, norm_q, tokens, meaningful):
        return True
    if _FOLLOWUP_PRONOUN_OR_DETAIL_RE.search(norm_q):
        if len(tokens) <= 5 and re.search(r"(?:^|\s)(?:ذلك|هذا|هذه|عنه|عنها|عنهم|فيه|فيها|الامر|الموضوع)(?:$|\s)", norm_q):
            return True
        if len(meaningful) <= 1 and len(tokens) <= 3 and tokens[0] in {"ليه", "لماذا", "متي", "امتي", "فين", "اين", "مين", "ازاي", "كيف", "وليه", "ومتي", "وفين", "ومين", "والتفاصيل", "التفاصيل", "تفاصيل"}:
            return True
    return False


def resolve_conversational_followup(
    query: str,
    history: list[dict[str, str]] | None,
) -> tuple[str, bool]:
    """Rewrite a dependent follow-up using the prior user turn without carrying stale constraints.

    Returns ``(resolved_query, used_followup)``. Unrelated new questions are
    returned unchanged with ``used_followup=False``.
    """
    converted = detect_and_convert_english_keyboard_arabic(str(query or "").strip())
    if not is_conversational_followup(converted, history):
        return converted, False

    user_turns = [
        str(turn.get("content") or "").strip()
        for turn in (history or [])
        if turn.get("role") == "user" and str(turn.get("content") or "").strip()
    ]
    if not user_turns:
        return converted, False

    # 0. Dual-entity comparison follow-up ("قارن بينهما", "ما الفرق بينهما")
    norm_conv = normalize_query_text(converted)
    if _DUAL_COMPARISON_FOLLOWUP_RE.search(norm_conv) and len(user_turns) >= 2:
        recent_govs: list[str] = []
        for ut in reversed(user_turns):
            for g in _detect_all_governorates_from_text(_normalize_arabic_for_match(ut)):
                if g not in recent_govs:
                    recent_govs.append(g)
                    if len(recent_govs) >= 2:
                        break
            if len(recent_govs) >= 2:
                break
        if len(recent_govs) >= 2:
            gov_a, gov_b = recent_govs[1], recent_govs[0]
            return f"قارن بين أخبار {gov_a} و{gov_b}", True
        recent_subjects: list[str] = []
        for ut in reversed(user_turns):
            ut_norm = normalize_query_text(ut)
            if _DUAL_COMPARISON_FOLLOWUP_RE.search(ut_norm):
                continue
            subj = _extract_turn_subject_for_comparison(ut)
            if subj and subj not in recent_subjects:
                recent_subjects.append(subj)
                if len(recent_subjects) >= 2:
                    break
        if len(recent_subjects) >= 2:
            return f"قارن بين {recent_subjects[1]} و{recent_subjects[0]}", True

    # Walk backwards to find the most recent *substantive* user turn (skipping
    # chained anaphoric/date-only follow-ups like "ماذا عن حالته اليوم؟" so a
    # 3rd turn "ماذا عن حالته منذ شهر" still anchors on "حالة الشارع المصري").
    prev_user = user_turns[-1]
    for candidate in reversed(user_turns):
        cand_converted = detect_and_convert_english_keyboard_arabic(candidate)
        cand_norm = normalize_query_text(cand_converted)
        cand_tokens = tokenize_query(cand_norm)
        cand_meaningful = meaningful_query_tokens(cand_converted)
        cand_stripped = [re.sub(r"^(?:طب|طيب|و|ف)", "", t) for t in cand_tokens]
        cand_is_anaphoric = bool(
            (_ANAPHORIC_FOLLOWUP_RE.search(cand_norm) and len(cand_tokens) <= 6)
            or _is_definite_or_elliptical_followup(
                cand_converted, cand_norm, cand_tokens, cand_meaningful
            )
        )
        cand_is_date_only = bool(
            any(t in _FOLLOWUP_DATE_ONLY_WORDS for t in cand_stripped)
            and not [
                t for t in cand_stripped
                if t and t not in _FOLLOWUP_DATE_ONLY_WORDS and t not in {"ما", "ماذا", "ايه", "عن", "في", "طب", "طيب", "و", "ف", "منذ", "قبل", "من"}
            ]
        )
        if not cand_is_anaphoric and not cand_is_date_only:
            prev_user = candidate
            break

    # Keep domain-only follow-ups intact so route_query_fast_path's broad-domain handler owns them.
    domain = classify_news_domain(converted)
    if (
        domain
        and is_broad_domain_request(converted)
        and _is_domain_only_followup(converted, domain)
    ):
        return converted, True

    # Gold-price carat/price/date continuation ("وعيار 21؟", "وبكام؟", "وغدا؟").
    # Resolve before the generic date-only branch so "وغدا؟" does not produce
    # a contradictory "اليوم غدا" query.
    if _is_gold_price_followup(converted, prev_user):
        return _resolve_gold_price_followup(converted, prev_user), True

    # Correction/refinement turn that restates the prior subject ("لا عاوزه
    # أعرف نسبة البطالة السنة ديه كام؟"): keep the user's refined wording and
    # only restore geographic context the user dropped, never stale topic words.
    if _is_correction_followup(converted, history):
        resolved = replace_current_year_phrase(converted.strip())
        norm_resolved = _normalize_arabic_for_match(resolved)
        norm_prev_all = _normalize_arabic_for_match(" ".join(user_turns))
        if re.search(r"(?:^|\s)(?:مصر|مصري|مصريه)(?:$|\s|[؟?.،,])", norm_prev_all) and not re.search(r"(?:^|\s)(?:مصر|مصري|مصريه)(?:$|\s|[؟?.،,])", norm_resolved):
            resolved = re.sub(r"\s*[؟?]\s*$", "", resolved) + " في مصر؟"
        else:
            prev_govs = _detect_all_governorates_from_text(norm_prev_all)
            current_govs = _detect_all_governorates_from_text(norm_resolved)
            if prev_govs and not current_govs:
                resolved = re.sub(r"\s*[؟?]\s*$", "", resolved) + f" في {prev_govs[0]}؟"
        return resolved, True

    norm_q = normalize_query_text(converted)
    norm_prev = _normalize_arabic_for_match(prev_user)
    new_govs = _detect_all_governorates_from_text(_normalize_arabic_for_match(converted))
    tokens = tokenize_query(norm_q)
    stripped_words = [re.sub(r"^(?:طب|طيب|و|ف)", "", t) for t in tokens]
    is_date_only = bool(
        any(t in _FOLLOWUP_DATE_ONLY_WORDS for t in stripped_words)
        and not [t for t in stripped_words if t and t not in _FOLLOWUP_DATE_ONLY_WORDS and t not in {"ما", "ماذا", "ايه", "عن", "في", "طب", "طيب", "و", "ف"}]
    )

    if new_govs and not is_date_only:
        # Replace prior governorate with the new one while preserving prior topic/subject.
        base_topic = _strip_governorates_and_dates(prev_user) or "أخبار"
        return f"{base_topic} في {new_govs[0]}", True

    if is_date_only:
        # Replace prior date constraint with the new date while preserving prior subject/governorate.
        base_without_date = re.sub(
            r"\b(?:اليوم|النهارده|النهاردة|امس|أمس|امبارح|إمبارح|انبارح|اول امبارح|أول إمبارح|الاسبوع الماضي|الأسبوع الماضي|الشهر الماضي)\b",
            " ",
            prev_user,
        )
        base_without_date = re.sub(r"\s+", " ", base_without_date).strip(" ؟?!،,")
        clean_date = re.sub(r"^(?:طب\s*و?|طيب\s*و?|و|ف)", "", converted.strip(" ؟?!")).strip()
        return f"{base_without_date} {clean_date}".strip(), True

    # Pronominal / anaphoric / detail follow-up: extract the prior user's core subject
    # (without carrying over stale source/media/date constraints such as "على يوتيوب").
    prev_clean = prev_user.strip(" ؟?!")
    if prev_clean and norm_prev:
        # Prefer the explicit topic phrase after "عن "/"حول "/"بشأن " when present
        # (e.g. "ما أبرز ما تناولته قنوات الأخبار المصرية على يوتيوب عن أسعار الذهب؟" -> "أسعار الذهب").
        topic_match = re.search(r"(?:عن|حول|بشأن|بشان)\s+(.+)$", prev_clean)
        prev_subject = topic_match.group(1).strip(" ؟?!،,") if topic_match else prev_clean
        prev_subject = re.sub(
            r"^(?:و|ف)?(?:من|مين)\s+(?:هو|هي)\s+",
            "",
            prev_subject,
        ).strip(" ؟?!،,")
        prev_subject = re.sub(
            r"\b(?:اليوم|النهارده|النهاردة|امس|أمس|امبارح|إمبارح|انبارح|يوتيوب|على يوتيوب|علي يوتيوب|فيديو|فيديوهات)\b",
            " ",
            prev_subject,
        )
        prev_subject = re.sub(r"\s+", " ", prev_subject).strip(" ؟?!،,") or prev_clean

        anaphoric_match = _ANAPHORIC_FOLLOWUP_RE.search(converted.strip(" ؟?!"))
        if anaphoric_match:
            raw_aspect = anaphoric_match.group(1)
            aspect = _FEMININE_CONSTRUCT_TO_NOUN.get(raw_aspect, raw_aspect)
            remainder = converted.strip(" ؟?!")
            remainder = re.sub(r"^(?:و?ماذا\s+عن|و?ما\s+عن|و?ايه\s+عن|و?إيه\s+عن|و?ما|طب\s*و?|طيب\s*و?)\s*", "", remainder).strip()
            remainder = _ANAPHORIC_FOLLOWUP_RE.sub(" ", remainder)
            remainder = re.sub(r"\s+", " ", remainder).strip(" ؟?!،,")
            norm_aspect = _normalize_arabic_for_match(aspect)
            norm_subj = _normalize_arabic_for_match(prev_subject)
            prefix = "" if (
                norm_aspect in norm_subj
                or (norm_aspect in {"سعر", "اسعار"} and any(w in norm_subj for w in ("سعر", "اسعار")))
                or (norm_aspect in {"حال", "حاله", "احوال", "وضع", "اوضاع"} and any(w in norm_subj for w in ("حال", "حاله", "احوال", "وضع", "اوضاع")))
            ) else f"{aspect} "
            resolved = f"{prefix}{prev_subject} {remainder}".strip()
            return re.sub(r"\s+", " ", resolved), True
        return f"{converted.strip(' ؟?!')} بخصوص {prev_subject}", True
    return converted, False


def _check_chitchat(norm_q: str, words: list[str]) -> str | None:
    """Return tailored chitchat response if query is purely conversational or an incomplete filler."""
    if not words:
        return "أهلًا بك! كيف يمكنني مساعدتك اليوم في متابعة أحدث أخبار مصر ومحافظاتها؟"

    clean_single = norm_q.strip()

    # 1. Negative responses / Declining ("لا", "لأ", "لا شكرا", "مش عاوز", "كلا", إلخ)
    neg_phrases = (
        "لا", "لأ", "لا شكرا", "لا يا فندم", "لا تسلم", "لا خلاص", "مش عاوز", "مش عايز",
        "مش محتاج", "لا مش عاوز", "لا مش عايز", "كلا", "ولا حاجه", "ولا حاجة", "مفيش",
        "ما فيش", "مش عايز حاجه", "مش عاوز حاجه", "لا كده تمام", "لا تمام", "خلاص مش عاوز", "خلاص مش عايز"
    )
    if clean_single in neg_phrases or (clean_single.startswith("لا ") and len(words) <= 3 and any(w in words for w in ("شكرا", "تسلم", "خلاص", "تمام", "يا"))):
        return "تمام، تحت أمرك في أي وقت! إذا احتجت معرفة أي أخبار أو قرارات رسمية أو أسعار، أنا في خدمتك دائمًا."

    # 2. Affirmative responses ("اه", "ايوه", "نعم", "اوكي", "ماشي", "تمام")
    aff_phrases = (
        "اه", "أه", "ايوه", "أيوة", "ايوة", "نعم", "اجل", "اوك", "اوكي", "ماشي", "ماشى",
        "تمام", "اكيد", "بالتاكيد", "طبعا", "ياريت", "يا ريت", "حاضر"
    )
    if clean_single in aff_phrases:
        return "تحت أمرك! تحب تسأل عن إيه بالظبط؟ يمكنك السؤال عن أخبار محافظة معينة، أسعار السلع والذهب، أو أهم أحداث اليوم."

    # 3. Single filler words ("عاوز", "عايز", "عاوزه", "عايزه", "اريد", "محتاج")
    if clean_single in ("عاوز", "عايز", "عاوزه", "عايزه", "اريد", "محتاج"):
        return "أهلًا بك! تحب تعرف أخبار عن إيه بالظبط؟ يمكنك السؤال عن محافظة معينة، أسعار السلع، أو أهم أحداث اليوم."

    # 4. Greetings (only pure/short greetings without an actual question or news payload)
    _QUESTION_OR_NEWS_TOKENS = {"ما", "ماذا", "ايه", "كم", "كام", "كيف", "متي", "اين", "فين", "سعر", "اسعار", "اخبار", "خبر", "حريق", "مباراه", "طقس"}
    if (
        any(clean_single.startswith(g) or clean_single == g for g in ("ازيك", "اهلا", "مرحبا", "هاي", "السلام عليكم", "سلام عليكم", "صباح الخير", "مساء الخير"))
        and len(words) <= 5
        and not set(words).intersection(_QUESTION_OR_NEWS_TOKENS)
    ):
        return "أهلًا بك! أنا المساعد الذكي لمنصة «رادار أخبار مصر». جاهز لإجابتك عن أحدث الأخبار، قرارات الحكومة، وأسعار السلع والخدمات."

    # 5. Thanks
    if any(w in words for w in ("شكرا", "شكرا لك", "تسلم", "تسلم ايدك", "يعطيك العافيه", "الله يعطيك العافيه")) and len(words) <= 4:
        return "العفو! في خدمتك دائمًا لمتابعة أي تطورات إخبارية أو استفسارات أخرى."

    # 6. Bot identity
    if any(clean_single.startswith(g) or clean_single == g for g in ("من انت", "مين انت", "عرف نفسك", "مين صممك")):
        return "أنا المساعد الذكي الرسمي لمنصة «رادار أخبار مصر»، أرصد وأوثق الأخبار والبيانات الرسمية من مختلف الصحف والمحافظات المصرية."

    # 7. Vague / Colloquial standalone question words ("ليه", "ازاي", "مين", "فين", "بص", "يعني", "طب وبعدين")
    vague_standalone = (
        "ليه", "ازاي", "إزاي", "مين", "فين", "بص", "اسمع", "يعني", "وبعدين", "طب وبعدين", "ايه ده", "إيه ده", "ايه دا"
    )
    if clean_single in vague_standalone or (len(words) == 1 and clean_single in ("ليه", "ازاي", "فين", "مين", "بص", "يا")):
        return "من فضلك وضح استفسارك أكثر، تحب تسأل عن خبر أو حدث أو قرار رسمي معين؟"

    # 8. Starting with "عاوز" or "عايز" with only filler words
    if words[0] in ("عاوز", "عايز", "عاوزه", "عايزه", "اريد") and len(words) <= 3:
        remaining = [w for w in words[1:] if w not in ("اعرف", "اسال", "اشوف", "خبر", "اخبار", "حاجه", "كدا", "كده")]
        if not remaining:
            return "تحت أمرك! عاوز تسأل عن أخبار محافظة معينة (زي الغربية أو الإسكندرية) ولا أسعار السلع والذهب ولا أهم أحداث النهاردة؟"

    # 9. Meaningless characters / Gibberish / Symbols / Numbers only
    has_arabic_letters = bool(re.search(r"[\u0600-\u06FF]", clean_single))
    if not has_arabic_letters and len(clean_single) <= 12:
        return "أهلًا بك! لم أفهم رسالتك جيدًا. يمكنك سؤالي عن أهم الأخبار، أخبار محافظة معينة، أو أسعار السلع والذهب."

    if len(words) == 1 and len(clean_single) <= 2 and clean_single not in ("مصر", "غزة", "قمح", "أرز", "رز", "فول", "ذهب"):
        return "أهلًا بك! من فضلك اكتب سؤالك أو الموضوع الذي تود الاستفسار عنه في أخبار مصر."

    # 10. Standalone relative date words without a topic ("وانبارح؟", "امبارح؟", "طب وانبارح؟", "النهارده؟")
    clean_no_punct = re.sub(r"[^\w\s]", " ", norm_q)
    clean_words = clean_no_punct.split()
    date_words = {"امبارح", "انبارح", "وامبارح", "وانبارح", "امس", "وامس", "النهارده", "والنهارده", "اليوم", "واليوم"}
    stripped_tokens = [re.sub(r"^(?:طب\s*و?|طيب\s*و?|و|ف)", "", w).strip() for w in clean_words]
    meaningful = [
        w for w in stripped_tokens
        if w not in ("ايه", "إيه", "عن", "في", "فى", "هو", "هي", "كام", "ده", "دا", "دي", "")
        and w not in date_words
    ]
    if not meaningful and any(w in date_words for w in stripped_tokens):
        if any(w in ("امبارح", "انبارح", "وامبارح", "وانبارح", "امس", "وامس") for w in stripped_tokens):
            return "تحب تسأل عن إيه بخصوص إمبارح؟ يمكنك سؤالي عن أهم أحداث وقرارات إمبارح، أخبار محافظة معينة، أو أسعار السلع والذهب."
        else:
            return "تحب تسأل عن إيه عن أخبار النهاردة؟ يمكنك سؤالي عن أهم الأخبار العاجلة، أخبار محافظة معينة، أو أسعار السلع والذهب."

    return None


def route_query_fast_path(
    query: str,
    history: list[dict[str, str]] | None = None,
) -> RoutedQuery | None:
    """Execute high-speed deterministic fast-path (0ms) using regex, tokenizers, and dictionaries."""
    query = detect_and_convert_english_keyboard_arabic(str(query or ""))
    resolved_query, used_followup = resolve_conversational_followup(query, history)
    if used_followup and resolved_query != query:
        query = resolved_query
    query = replace_current_year_phrase(query)
    norm_q = _normalize_arabic_for_match(query)
    words = norm_q.split()

    # 0. Hard-invalid fragments must not be turned into chitchat. The product
    # contract requires the formal incomplete-question response for inputs such
    # as "محتاج", "آخر", "ما", "ليه", and "الأخبار؟".
    if is_hard_invalid_input(query):
        return RoutedQuery(
            intent="invalid_question",
            original_query=query,
            chitchat_reply=FORMAL_INVALID_REPLY,
            confidence_source="fast_path",
        )

    # 0b. A bare president question is self-contained. Conversation history
    # must not turn it into a city/category filter or a greeting; the RAG
    # engine answers it deterministically from cited evidence.
    if _BARE_PRESIDENT_QUESTION_RE.fullmatch(norm_q.strip()):
        return RoutedQuery(
            intent="news_search",
            original_query=query,
            confidence_source="fast_path",
        )

    # 1. Chitchat & Conversational Filter
    chitchat_reply = _check_chitchat(norm_q, words)
    if chitchat_reply:
        return RoutedQuery(
            intent="chitchat",
            original_query=query,
            chitchat_reply=chitchat_reply,
            confidence_source="fast_path",
        )

    # 1a. Broad domain questions and domain-changing follow-ups. These are
    # handled deterministically before the generic latest-news/invalid gates:
    # "أحوال مصر السياسية" is a political overview, while "وماذا عن الاقتصاد؟"
    # after a political overview preserves the overview structure and changes
    # only the domain.
    domain = classify_news_domain(query)
    broad_domain = is_broad_domain_request(query)
    understanding = understand_query(query)
    if domain and broad_domain:
        latest_days, latest_target = _extract_timeframe_days_and_date(norm_q)
        temporal = _resolve_temporal_filter(query)
        return RoutedQuery(
            intent="news_search",
            original_query=query,
            category=DOMAIN_CATEGORY.get(domain),
            source_name=understanding.channel_or_publisher,
            timeframe_days=latest_days or 7,
            target_date=latest_target or str(temporal["target_date"] or "") or None,
            date_from=str(temporal["date_from"] or "") or None,
            date_to=str(temporal["date_to"] or "") or None,
            date_basis=str(temporal["date_basis"]),
            domain=domain,
            broad_domain=True,
            requested_source_type=understanding.requested_source_type,
            media_subintent=understanding.media_subintent,
            channel_or_publisher=understanding.channel_or_publisher,
            confidence_source="fast_path",
        )

    # 1b. Broad latest-news requests are a first-class deterministic intent.
    # They are answered from recent indexed newspaper rows, without YouTube
    # discovery or an LLM router call.
    if understanding.intent == "latest_news":
        latest_days, latest_target = _extract_timeframe_days_and_date(norm_q)
        temporal = _resolve_temporal_filter(query)
        return RoutedQuery(
            intent="latest_news",
            original_query=query,
            timeframe_days=latest_days or 7,
            target_date=latest_target or str(temporal["target_date"] or "") or None,
            date_from=str(temporal["date_from"] or "") or None,
            date_to=str(temporal["date_to"] or "") or None,
            date_basis=str(temporal["date_basis"]),
            confidence_source="fast_path",
        )

    # 1c. Bare topics and other ambiguous fragments are clarified before the
    # LLM router, retrieval, or consent creation.
    if understanding.intent in {"invalid_question", "ambiguous_clarification"}:
        return RoutedQuery(
            intent=understanding.intent,
            original_query=query,
            chitchat_reply=FORMAL_INVALID_REPLY,
            confidence_source="fast_path",
        )

    # 2. Extract Geo Entities (City + Governorate)
    institutional_govs = institutional_governorates(norm_q) | location_verification_governorates(norm_q)
    city_name, city_gov = _detect_city_from_text(norm_q)
    if city_gov in institutional_govs:
        city_name, city_gov = None, None
    detected_govs = [
        governorate
        for governorate in _detect_all_governorates_from_text(norm_q)
        if governorate not in institutional_govs
    ]
    governorate = city_gov or (detected_govs[0] if detected_govs else None)

    # 3. Extract Category & Topics
    category = _detect_category_from_text(norm_q)
    topic_label, topic_stem = _detect_topic_stem(norm_q)
    source_name = _detect_source_from_text(norm_q) or understanding.channel_or_publisher

    # 4. Extract Timeframes
    timeframe_days, target_date = _extract_timeframe_days_and_date(norm_q)
    if not target_date:
        target_date = _extract_target_date_from_question(norm_q)
    if not target_date and not timeframe_days:
        # Check without conversational prefixes (e.g. 'طب وانبارح' -> 'انبارح', 'وامبارح' -> 'امبارح')
        stripped_w = re.sub(r"^(?:طب\s*و?|طيب\s*و?|و|ف)", "", norm_q).strip()
        timeframe_days, target_date = _extract_timeframe_days_and_date(stripped_w)
        if not target_date:
            target_date = _extract_target_date_from_question(stripped_w)
    temporal = _resolve_temporal_filter(query)
    if temporal["target_date"]:
        target_date = str(temporal["target_date"])
    date_from, date_to, date_basis = temporal["date_from"], temporal["date_to"], str(temporal["date_basis"])

    # 5. Multi-turn Carry-over: Disabled per user preference (stateless queries)

    # 6. Comparison detection
    is_comparative = len(detected_govs) >= 2 and any(p in norm_q for p in ("قارن", "مقارن", "اكثر", "اكبر", "بين"))
    if is_comparative:
        return RoutedQuery(
            intent="comparison",
            original_query=query,
            governorate=governorate,
            city=city_name,
            category=category,
            topic=topic_label,
            topic_stem=topic_stem,
            timeframe_days=timeframe_days,
            target_date=target_date,
            date_from=date_from, date_to=date_to, date_basis=date_basis,
            is_comparative=True,
            govs_comparison=detected_govs[:2],
            confidence_source="fast_path",
        )

    # 7. Count / Stats questions
    is_stats = _is_count_or_stats_question(norm_q)
    if is_stats:
        return RoutedQuery(
            intent="count_stats",
            original_query=query,
            governorate=governorate,
            city=city_name,
            category=category,
            topic=topic_label,
            topic_stem=topic_stem,
            source_name=source_name,
            timeframe_days=timeframe_days,
            target_date=target_date,
            date_from=date_from, date_to=date_to, date_basis=date_basis,
            is_count=True,
            confidence_source="fast_path",
        )

    # 8. High-Impact & Trend questions
    q_tokens = _extract_query_tokens(query)
    is_top_news = any(t in norm_q for t in HIGH_IMPACT_TRIGGERS) or _is_general_top_news_question(
        q_tokens=q_tokens,
        detected_gov=governorate,
        detected_cat=category,
        topic_stem=topic_stem,
        norm_q=norm_q,
    )
    if is_top_news:
        return RoutedQuery(
            intent="high_impact",
            original_query=query,
            governorate=governorate,
            city=city_name,
            category=category,
            timeframe_days=timeframe_days or 1,
            target_date=target_date,
            date_from=date_from, date_to=date_to, date_basis=date_basis,
            confidence_source="fast_path",
        )

    # 9. Standard News Search (Fast-Path resolved if governorate, category, topic, or date detected)
    if governorate or category or topic_label or target_date or timeframe_days or date_from or date_to or source_name:
        return RoutedQuery(
            intent="news_search",
            original_query=query,
            governorate=governorate,
            city=city_name,
            category=category,
            topic=topic_label,
            topic_stem=topic_stem,
            source_name=source_name,
            timeframe_days=timeframe_days,
            target_date=target_date,
            date_from=date_from, date_to=date_to, date_basis=date_basis,
            # Domain constraint belongs to broad overview questions. A specific
            # subject that happens to contain one domain keyword (for example
            # "دعم الطلاب ذوي الإعاقة" containing "دعم") must not be narrowed to
            # an unrelated sector such as economy.
            domain=domain if broad_domain else None,
            requested_source_type=understanding.requested_source_type,
            media_subintent=understanding.media_subintent,
            channel_or_publisher=understanding.channel_or_publisher,
            confidence_source="fast_path",
        )

    # An institutional address (e.g. سفارة فلسطين بالقاهرة) is a specific news
    # subject, not a generic query. Keep it deterministic so the LLM router
    # cannot reintroduce the location as a governorate filter.
    if institutional_govs:
        return RoutedQuery(
            intent="news_search",
            original_query=query,
            governorate=None,
            city=None,
            category=category,
            topic=topic_label,
            topic_stem=topic_stem,
            source_name=source_name,
            timeframe_days=timeframe_days,
            target_date=target_date,
            date_from=date_from, date_to=date_to, date_basis=date_basis,
            requested_source_type=understanding.requested_source_type,
            media_subintent=understanding.media_subintent,
            channel_or_publisher=understanding.channel_or_publisher,
            confidence_source="fast_path",
        )

    # 10. Named-entity / specific-subject questions (e.g. "من هو إياد الموجي؟",
    # "ما قصة ...", or any query carrying meaningful content tokens) must route
    # deterministically to news_search so a small LLM router cannot misclassify
    # them into count_stats or chitchat.
    if meaningful_query_tokens(query):
        return RoutedQuery(
            intent="news_search",
            original_query=query,
            governorate=governorate,
            city=city_name,
            category=category,
            topic=topic_label,
            topic_stem=topic_stem,
            source_name=source_name,
            timeframe_days=timeframe_days,
            target_date=target_date,
            date_from=date_from, date_to=date_to, date_basis=date_basis,
            requested_source_type=understanding.requested_source_type,
            media_subintent=understanding.media_subintent,
            channel_or_publisher=understanding.channel_or_publisher,
            confidence_source="fast_path",
        )

    # If completely generic or complex, return None to trigger LLM parsing or fallback
    return None


def route_query_with_llm(
    query: str,
    history: list[dict[str, str]] | None = None,
) -> RoutedQuery:
    """Use local Qwen LLM with temperature=0 to parse ambiguous queries into structured JSON."""
    today_str = datetime.now(CAIRO_TZ).date().isoformat()
    system_prompt = f"""You are an expert Arabic Query Understanding Router for Egypt News Intelligence.
Current Cairo date is {today_str}.
Analyze ONLY the current user query and extract exact JSON.
CRITICAL TOPIC-SHIFT RULE: If the current query introduces a new topic, entity, or self-contained question, COMPLETELY IGNORE any previous context constraints (governorate, category, date, or topic). Never mix unrelated prior turns into a new question.
{{
  "intent": "news_search" | "count_stats" | "high_impact" | "chitchat",
  "governorate": "Name of Egyptian Governorate" or null,
  "city": "Name of Egyptian city" or null,
  "category": "سياسة" | "اقتصاد" | "حوادث" | "رياضة" | "صحة" | "تعليم" | "فن" | "تكنولوجيا" | "مجتمع" or null,
  "topic": "Search keyword or subject" or null,
  "timeframe": "today" | "yesterday" | null
}}
Return ONLY valid JSON. No conversational text."""

    user_prompt = f"Query: {query}"
    if history and is_conversational_followup(query, history):
        recent_turns = "\n".join([f"{h.get('role', 'user')}: {h.get('content', '')}" for h in history[-2:]])
        user_prompt = f"Previous context:\n{recent_turns}\n\nCurrent Query: {query}"

    cfg = get_rag_llm_config()
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 120,
    }

    try:
        req = urllib.request.Request(
            cfg["base_url"],
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg['api_key']}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=float(cfg["timeout"])) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))
        raw_content = resp_data["choices"][0]["message"]["content"].strip()
        # Parse JSON
        m = re.search(r"\{.*\}", raw_content, re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            intent = data.get("intent") or "news_search"
            norm_q = _normalize_arabic_for_match(query)
            # Never allow the 3B LLM router to hijack a factual/entity question
            # into whole-DB count_stats or chitchat.
            if intent == "count_stats" and not _is_count_or_stats_question(norm_q):
                intent = "news_search"
            if intent == "chitchat" and meaningful_query_tokens(query):
                intent = "news_search"
            gov = data.get("governorate")
            city = data.get("city")
            if city and not gov and city in _EGYPT_CITIES_TO_GOV:
                gov = _EGYPT_CITIES_TO_GOV[city]
            if gov and gov not in EGYPT_GOVERNORATES:
                gov = None
            if gov and gov in institutional_governorates(_normalize_arabic_for_match(query)):
                gov = None
                city = None

            target_date = None
            tf = data.get("timeframe")
            today = datetime.now(CAIRO_TZ).date()
            if tf == "today":
                target_date = today.isoformat()
            elif tf == "yesterday":
                target_date = (today - timedelta(days=1)).isoformat()

            temporal = _resolve_temporal_filter(query)
            return RoutedQuery(
                intent=intent if intent in ("chitchat", "count_stats", "high_impact", "news_search") else "news_search",
                original_query=query,
                governorate=gov,
                city=city,
                category=data.get("category"),
                topic=data.get("topic"),
                target_date=target_date or temporal["target_date"],
                date_from=temporal["date_from"], date_to=temporal["date_to"], date_basis=str(temporal["date_basis"]),
                is_count=(intent == "count_stats"),
                confidence_source="llm",
            )
    except Exception as e:
        logger.warning("LLM router failed or timed out (%s), safely falling back to standard search", e)

    # Safe Fallback to standard news_search with original query
    return RoutedQuery(
        intent="news_search",
        original_query=query,
        confidence_source="fallback",
    )


def route_query(
    query: str,
    history: list[dict[str, str]] | None = None,
    allow_llm_fallback: bool = True,
) -> RoutedQuery:
    """Production Two-Stage Router: Fast-path first (0ms), then LLM fallback if needed."""
    # Stage 1: Fast-Path
    routed = route_query_fast_path(query=query, history=history)
    if routed is not None:
        return routed

    # Stage 2: LLM Router (if permitted and fast-path was uncertain)
    if allow_llm_fallback:
        return route_query_with_llm(query=query, history=history)

    # Stage 3: Immediate Fallback
    return RoutedQuery(
        intent="news_search",
        original_query=query,
        confidence_source="fallback",
    )
