"""Evidence sufficiency for retrieval-first RAG.

Non-empty retrieval is not the same as sufficient evidence. A generic Arabic
stem such as ``نار`` can match a factory-fire story for a Gaza ceasefire
question. This module extracts the question's entity and claim terms, measures
how much of each retrieved item actually covers them, and returns the items
that are safe to use as answer evidence.

It deliberately uses only lightweight lexical coverage. It does not call an
LLM, the YouTube Data API, or any network service.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Iterable, Mapping
from zoneinfo import ZoneInfo

from src.arabic_query import (
    RELATION_SYNONYMS,
    arabic_morphological_variants,
    base_token,
    detect_and_convert_english_keyboard_arabic,
    relation_matches_text,
    relation_terms_for_text,
)
from src.llm_analyzer import EGYPT_GOVERNORATES, _normalize_arabic_for_match
from src.location_reference import INSTITUTION_WORDS, location_verification_places

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|[\u0600-\u06FF]+")
_ARABIC_PUNCTUATION_RE = re.compile(r"[\u060C\u061B\u061F\u066A-\u066D\u06D4]")
# Match synthetic test/document code markers (containing digits or underscore codes),
# never ordinary uppercase news acronyms like IMF, GDP, USA, UNRWA, BBC, NATO.
_MARKER_RE = re.compile(
    r"(?!(?:COVID-19|covid-19)\b)(?:[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]*\d[A-Za-z0-9]*)+|[A-Z]{2,}[A-Z0-9]*_[A-Z0-9_-]+|[A-Z]{2,}[A-Z0-9_-]*\d[A-Z0-9_-]*)",
    re.IGNORECASE,
)
_CHUNK_HEADER_TAG_RE = re.compile(
    r"\[(?:\d+|\?)\s*-\s*(?:\d+|\?)\s*ms\](?:\[[^\]]*\]){0,2}\s*|"
    r"\[[^\]]*\|\s*التاريخ:\s*\d{4}-\d{2}-\d{2}[^\]]*\]\s*"
)
# Synthetic ingestion headers ("[المصدر: صدى البلد | القسم: أخرى | التاريخ: ... |
# الكيانات: ...]") are metadata, never factual prose. They must not satisfy
# entity coverage for weather, USD, or any other question.
_METADATA_HEADER_RE = re.compile(
    r"\[(?=[^\]]*(?:المصدر|القسم|الكيانات|المحافظة|المحافظه|التاريخ)\s*:)[^\]]*\]\s*"
)
_NON_LOCATION_BI_STEMS = frozenset({
    "فعل", "كامل", "دولار", "قانون", "نسبه", "تعاون", "تالي", "تحديد",
    "اضافه", "تزامن", "اتفاق", "رغم", "عكس", "ضبط", "تاكيد", "طبع",
    "اقتصاد", "اتحاد", "صحه", "تعليم", "رياضه", "اسعار", "سعر", "ذهب",
    "دهب", "عمله", "جنيه", "مليار", "مليون", "شعب", "دوله", "حكومه",
    "مجلس", "وزاره", "برلمان", "رئيس", "وزير", "واقعه", "تحقيق",
})
# Places stripped from subject_terms by _NEWS_CONTEXT_PLACE_STEMS still need
# location-qualifier checks (e.g., "غزة" must reject "غلاف غزة").
_EXPLICIT_COUNTRY_LOCATION_STEMS = frozenset({"غزه"})
_ISO_DATE_RE = re.compile(r"^(?:19|20)\d{2}-\d{1,2}-\d{1,2}$")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
# Calendar words are time filters, not subject entities. The retrieval layer
# already applies the date window; requiring the article text to repeat the
# month/year would reject otherwise relevant evidence.
_DATE_MONTH_STEMS = {
    "يناير", "فبراير", "مارس", "ابريل", "مايو", "يونيو", "يونيه",
    "يوليو", "يوليه", "اغسطس", "سبتمبر", "اكتوبر", "نوفمبر", "ديسمبر",
}

_QUESTION_STOPWORDS = {
    "ما", "ماذا", "هل", "كيف", "اين", "متي", "امتي", "ليه", "ايه", "إيه",
    "من", "عن", "في", "فى", "علي", "على", "الي", "إلى", "مع", "هو", "هي",
    "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "الذين", "كان", "كانت",
    "قال", "قالت", "يقول", "تقول", "صرح", "صرحت", "اكد", "أكد", "اكدت", "أكدت",
    "هل", "هلا", "لو", "سمعت", "اعرف", "أعرف", "يريد", "تريد",
    "the", "a", "an", "of", "in", "on", "for", "and", "to", "is", "are",
    "was", "were", "what", "who", "when", "where", "why", "how", "did",
    "does", "do", "about", "with", "from", "by", "at", "as", "that", "this",
    # English request/report framing. These words describe the task, not the
    # subject, and must not dilute subject coverage.
    "summarize", "summarise", "summary", "tell", "give", "show", "list",
    "please", "latest", "recent", "news", "update", "updates", "report",
    "reports", "article", "articles", "headline", "headlines", "story",
    "stories",
    "خلال", "خلاله", "متعلق", "متعلقه", "متعلقة", "بشان", "بشأن", "بسبب", "حول", "حيث",
    "اي", "أي", "اكثر", "أكثر", "اقل", "أقل", "لديها", "لديه", "منها", "منه",
    "فيه", "فيها", "عنها", "عنه", "بين", "بينهما", "مقابل", "نحو", "وفق",
    "وفقا", "وفقاً", "حسب", "طبقا", "طبقاً", "ضمن", "عبر", "خلالها",
    "او", "أو", "يوم", "يومين", "اليومين", "ايام", "أيام",
    "اسبوع", "أسبوع", "اسابيع", "أسابيع", "شهر", "شهرين", "اشهر", "أشهر",
    "سنه", "سنة", "سنتين", "سنوات", "ساعات", "ساعه", "ساعة", "ليله",
    "ليلة", "فتره", "فترة", "المده", "مدة", "منذ", "خلال",
    "شهد", "شهدت", "شهدتها", "شهدته", "شهدها", "يشهد", "تشهد", "تشهدها", "تشهده",
    "حدثت", "يحدث", "تحدث", "وقع", "وقعت", "يقع", "تقع", "جرى", "جرت", "يجري", "تجري",
    "حصل", "حصلت", "بيحصل", "تصدرت", "تصدر", "يتصدر", "تتصدر", "مرت", "تمر", "دارت", "يدور", "تدور",
    "توجد", "يوجد", "موجود", "موجوده", "موجودة", "هناك",
    "تتناول", "يتناول", "تناولت", "تناول", "تناولته", "تناوله", "تناولتها", "تتناوله", "تتناولها", "تتحدث", "يتحدث", "تحدثت",
    "تغطي", "يغطي", "غطت", "تستعرض", "يستعرض", "تعرض", "يعرض", "عرضت",
    "لخص", "لخّص", "تلخيص", "اذكر", "اشرح", "وضح",
    "ورد", "وردت", "يرد", "ترد", "جاء", "جاءت", "ذكر", "ذكرت", "بها", "به",
    "اوردت", "أوردت", "اورد", "أورد", "نقلت", "نقل", "كشفت", "كشف",
    "اشارت", "أشارت", "اشار", "أشار", "افادت", "أفادت", "افاد", "أفاد",
    "بثت", "بث", "اذاعت", "أذاعت", "نشرت", "نشر",
    # Egyptian Arabic colloquial conversational fillers (never subject entities).
    "طيب", "يعني", "يعنى", "كدا", "كده", "حاجه", "حاجة",
    "قولي", "قولى", "قلي", "تقولي", "تقولى", "تقول", "اخبرني", "أخبرني",
    "كلمني", "حدثني", "عرفني", "ممكن", "عايز", "عاوز", "عايزه", "عاوزه",
    "محتاج", "عندك", "فيه", "فيش", "مفيش", "امال", "أمال", "اومال",
    "بص", "معلش", "فضلك", "تقدر", "بخصوص", "بالنسبه", "بالنسبة",
    "عامل", "عامله", "عاملة", "تسير", "يسير", "اللي", "بتواجه", "تواجه", "يواجه",
    "دورلي", "دور", "ابحث", "هاتلي", "اشوف", "بتشرح", "تشرح", "يشرح",
    "المصريين", "مصريين", "اخيره", "أخيرة",
    "find", "explaining", "explain", "videos", "video", "newspaper",
    "situation", "situations", "problems", "issues", "challenges",
    # Comparative framing words (not news subjects).
    "قارن", "مقارنه", "مقارنة", "بينهما", "بينهم", "الفرق", "فرق", "ايهما", "أيهما", "مقابل",
}

_GENERIC_MODIFIERS = {
    "اخبار", "أخبار", "خبر", "خبرين", "الخبر", "الخبرين", "اهم", "أهم",
    "ابرز", "أبرز", "اخر", "آخر", "احدث", "أحدث", "جديد", "جديده", "جديدة",
    "تفاصيل", "تطورات", "تطور", "مستجدات", "احداث", "أحداث", "حدث",
    "ملخص", "حصاد", "موجز", "نشره", "نشرة", "نشرات", "تغطيه", "تغطية", "تغطيات", "مؤخرا", "مؤخراً",
    "فيديو", "فيديوهات", "مقطع", "مقاطع", "يوتيوب", "قناة", "قناه", "قنوات",
    "اخباري", "إخباري", "اخباريه", "إخبارية", "اخبارية", "إخباريه",
    "تلفزيون", "تلفزيوني", "تلفزيونيه", "تلفزيونية", "تليفزيون", "تليفزيوني", "تليفزيونيه", "تليفزيونية",
    "فضائي", "فضائيه", "فضائية", "فضائيات",
    "اعلام", "إعلام", "اعلامي", "إعلامي", "اعلاميه", "إعلامية", "وسائل", "وسيله", "وسيلة",
    "صحفي", "صحفيه", "صحفية", "صحف", "صحيفه", "صحيفة", "جرائد", "جريده", "جريدة", "مواقع",
    "مرئي", "مرئيه", "مرئية", "مصور", "مصوره", "مصورة", "مذاع", "مذاعه", "مذاعة", "اذاعي", "اذاعيه", "إذاعية",
    "منشور", "منشوره", "منشورة", "متداول", "متداوله", "متداولة", "محتوي", "محتوى",
    "برنامج", "برامج", "تحليل", "تحليلات", "لقاءات", "مقابلات",
    "مقال", "مقالات", "عنوان", "عناوين", "تقرير", "تقارير", "بيان", "بيانات",
    "حول", "بشان", "بشأن", "اليوم", "النهارده", "النهاردة", "امس", "أمس",
    "امبارح", "انبارح", "النبارح", "البارح", "البارحه", "غدا", "غداً", "بكره",
    "الان", "الآن", "حاليا", "حالياً", "الماضي", "الماضيه", "السابق",
    "قطاع", "منطقه", "منطقة", "محافظه", "محافظة", "مدينه", "مدينة",
    "نادي", "النادي",
    "تصريح", "تصريحات", "لقاءات", "مقابلات", "وثائقي", "وثائقيات",
    "مشاكل", "مشكله", "مشكلة", "قضايا", "قضيه", "قضية", "تحديات", "تحدي",
    "وضع", "اوضاع", "أوضاع", "حاله", "حالة", "احوال", "أحوال",
    "مصري", "مصريه", "مصرية", "المصري", "المصرية", "المصريه",
    "حقيقي", "حقيقية", "حقيقة", "حقيقه", "رسمي", "رسمية", "اخير", "أخير",
    "كبير", "كبيره", "صغير", "صغيره", "محتمل", "محتمله", "عاجل", "عاجله",
    "يناير", "فبراير", "مارس", "ابريل", "أبريل", "مايو", "يونيو", "يوليو",
    "اغسطس", "أغسطس", "سبتمبر", "اكتوبر", "أكتوبر", "نوفمبر", "ديسمبر",
}

_LOCATIVE_CUES = {
    "في", "فى", "داخل", "بمنطقه", "بمنطقة", "بمحافظه", "بمحافظة",
    "بمدينه", "بمدينة", "قرب", "بالقرب", "عند", "امام", "أمام",
    "خارج", "وسط", "بجوار",
}
_NORMALIZED_LOCATIVE_CUES = {
    _normalize_arabic_for_match(word) for word in _LOCATIVE_CUES
}

# A location can appear in the text without being the place where the event
# happened. "غلاف غزة" (the Gaza envelope) is not Gaza itself, and "محيط
# المنطقة" is not inside that area. These qualifiers are generic, not tied to
# a particular country or event.
_LOCATION_QUALIFIER_CUES = {
    _normalize_arabic_for_match(word)
    for word in (
        "غلاف", "بغلاف", "الغلاف",
        "محيط", "بمحيط", "المحيط",
        "حدود", "بحدود", "الحدود",
        "قرب", "بالقرب", "خارج", "بخارج",
    )
}

_CLAIM_WORDS = {
    "وقف", "اطلاق", "نار", "اتفاق", "قرار", "تصريح", "تصريحات", "موقف",
    "زياره", "اجتماع", "لقاء", "مباحثات", "مفاوضات", "ازدهار", "أزمة", "ازمه",
    "ارتفاع", "انخفاض", "انفجار", "انفجارات", "حريق", "حرائق", "حادث", "حادثه",
    "حوادث", "تصادم", "انهيار", "غرق", "سيول", "سيل", "امطار", "مطر",
    "فيضان", "فيضانات", "زلزال", "زلازل", "جريمه", "جرائم", "مقتل", "وفاه",
    "وفاة", "اصابه",
    "إصابة", "اعتقال", "حكم", "توقيع", "اعلان", "إعلان", "تحذير", "مطالبه",
    "مطالبة", "رفض", "موافقه", "موافقة", "دعم", "عقوبات", "تعيين", "استقاله",
    "استقالة", "ترشح", "فوز", "خساره", "خسارة", "هدف", "مباراه", "مباراة",
    "سعر", "اسعار", "أسعار", "غلاء", "تكلفه", "تكلفة", "زياده", "زيادة",
    "خفض", "تثبيت", "تعويم", "اقتراض", "استثمار", "تشغيل", "افتتاح",
    "اغلاق", "إغلاق", "تعطيل", "تسريب", "هجوم", "ضربه", "ضربة", "غاره",
    "غارة", "اشتباك", "قتل", "اسير", "أسير", "اسرى", "أسرى", "تهجير",
    "عوده", "عودة", "عبور", "فتح", "اغتيال", "إغتيال", "محاوله", "محاولة",
    "تحقيق", "اتهام", "ادانه", "إدانة", "براءه", "براءة", "حبس", "غرامه",
    "غرامة", "تراجع", "تقدم", "انسحاب", "انتشار", "سيطره", "سيطرة",
    "استهداف", "قصف", "دمار", "اعمار", "إعمار", "مساعدات", "اغاثه", "إغاثة",
    "مجاعه", "مجاعة", "وباء", "مرض", "علاج", "لقاح", "اصابات", "إصابات",
    "وفيات", "نتائج", "نتيجه", "نتيجة", "مباريات", "بطوله", "بطولة",
    "تصويت", "انتخابات", "ترشيح", "تعيينات", "اقاله", "إقالة",
    "انتحار", "انتحرت", "انتحر",
    # Transfers/transactions are claims about a named person or club, not a
    # generic topic modifier. Treating "انتقال" as an entity made an article
    # about a different player's move look fully on-topic.
    "انتقال", "ضم", "تعاقد", "صفقه", "صفقة", "رحيل",
}

_NORMALIZED_CLAIM_STEMS = {_normalize_arabic_for_match(word) for word in _CLAIM_WORDS}
_NORMALIZED_STOPWORDS = {_normalize_arabic_for_match(word) for word in _QUESTION_STOPWORDS}
_NORMALIZED_GENERIC = {_normalize_arabic_for_match(word) for word in _GENERIC_MODIFIERS}

# "في تصفيات كأس أفريقيا" is a competition stage, not a place. The locative
# cue heuristic must not turn event/competition nouns into location filters.
_NON_LOCATION_EVENT_STEMS = {
    _normalize_arabic_for_match(word)
    for word in (
        "تصفيات", "تصفي", "مباراة", "مباراه", "بطولة", "بطوله",
        "دوري", "كأس", "كاس", "مونديال", "أولمبياد", "اولمبياد",
    )
}
_NORMALIZED_GOVERNORATES = {_normalize_arabic_for_match(g) for g in EGYPT_GOVERNORATES}
_NORMALIZED_INSTITUTION_WORDS = {
    _normalize_arabic_for_match(word) for word in INSTITUTION_WORDS
}
_STEMMED_GOVERNORATES = {
    re.sub(r"^(?:[وفبك])?(?:ال|لل)", "", _normalize_arabic_for_match(g))
    for g in EGYPT_GOVERNORATES
}
# Geographic news contexts that name a place rather than a news subject. Egyptian
# governorates are already surfaced through the location machinery; these
# additional news geographies (for example Gaza) behave the same way, so a
# topic question such as "خيام غزة" (tents in Gaza) requires coverage of the
# topic while the place itself is validated through the normal evidence checks.
_NEWS_CONTEXT_PLACE_STEMS = frozenset(
    normalized
    for normalized in (
        _normalize_arabic_for_match("غزة"),
        _normalize_arabic_for_match("الضفة الغربية"),
        _normalize_arabic_for_match("غزة الشمالية"),
    )
    if normalized
)


def normalize_text(value: str) -> str:
    """Normalize Arabic/English text for term coverage checks."""
    return _normalize_arabic_for_match(value or "").replace("\u0640", "")


def stem_token(token: str) -> str:
    """Public wrapper for the question-term stemmer."""
    return _strip_affixes(token)


_CONJUNCTION_STRIPPABLE_BASES = frozenset(
    _normalize_arabic_for_match(w)
    for w in (
        "ما", "ماذا", "هل", "كيف", "اين", "أين", "متي", "متى", "امتي", "امتى",
        "ليه", "لماذا", "ايه", "إيه", "مين", "فين", "كم", "كام", "من", "عن",
        "في", "فى", "علي", "على", "الي", "إلى", "مع", "هو", "هي", "هذا", "هذه",
        "اخر", "آخر", "احدث", "أحدث", "اهم", "أهم", "ابرز", "أبرز", "اخبار", "أخبار",
        "خبر", "تفاصيل", "تطورات", "مستجدات", "احداث", "أحداث", "ملخص", "موجز",
    )
)


def _is_stopword_or_generic_token(raw_norm: str, stem: str) -> bool:
    if (
        raw_norm in _NORMALIZED_STOPWORDS
        or stem in _NORMALIZED_STOPWORDS
        or raw_norm in _NORMALIZED_GENERIC
        or stem in _NORMALIZED_GENERIC
    ):
        return True
    # Arabic conjunctions و / ف frequently attach directly to interrogatives and
    # news modifiers (وما, وهل, وكيف, وماذا, وأين, وآخر, وأخبار, فما, فهل).
    for candidate in (raw_norm, stem):
        if len(candidate) >= 3 and candidate[0] in ("و", "ف"):
            stripped = candidate[1:]
            if stripped in _CONJUNCTION_STRIPPABLE_BASES:
                return True
    return False
def _strip_affixes(token: str) -> str:
    token = normalize_text(token)
    token = token.replace("\u0640", "")
    token = _ARABIC_PUNCTUATION_RE.sub("", token)
    token = token.strip("؟?،,.:;!«»\"'()[]{}")
    # Only strip a conjunction/preposition when it is attached to the definite
    # article (والقاهرة، بالقاهرة، للإطلاق). Stripping bare و/ف/ب/ل corrupts
    # words such as فلسطين and وقف.
    token = re.sub(r"^(?:[وفبك])?(?:ال|لل)", "", token)
    return token.strip()


def _stem_match_suffix(token: str) -> str:
    """Reduce common Arabic plural suffixes for coverage matching.

    This is intentionally conservative: it only strips sound plural endings,
    which are enough to align مستشفيات/مستشفى and تصريحات/تصريح without
    mangling singular words.
    """
    if len(token) > 5 and token.endswith("ات"):
        return token[:-2]
    return token


# Surface forms that request a relation ("مواعيد", "أسباب", "نتيجة", ...).
# They stay in entity/claim lists for backward compatibility, but they are not
# counted as the question's subject when deciding whether an item is on-topic.
_RELATION_SURFACE_STEMS = {
    _stem_match_suffix(_strip_affixes(variant))
    for variants in RELATION_SYNONYMS.values()
    for variant in variants
} | {
    base_token(variant)
    for variants in RELATION_SYNONYMS.values()
    for variant in variants
}

# Some relation synonyms are also ordinary subjects. "الشارع المصري" names the
# subject (the Egyptian street), while "في أي مكان" asks for a place. Keep the
# street noun available for subject coverage so a transcript that says
# "الشارع المصري" is not rejected merely because "مكان" lists "شارع".
_SUBJECT_KEEP_STEMS = {"شارع", "شوارع"}


def _subject_terms_from_entities(entities: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        term
        for term in entities
        if (term not in _RELATION_SURFACE_STEMS or term in _SUBJECT_KEEP_STEMS)
        and term not in _NEWS_CONTEXT_PLACE_STEMS
    )


# Relations that require a specific kind of answer, not merely the topic.
# "حقيقة", "تفاصيل", and "تطور" are deliberately soft: a factual report or a
# recent development story can satisfy them without using those literal words.
_HARD_RELATION_TERMS = {
    "موعد", "سبب", "نتيجه", "سعر", "عدد", "موقف", "مكان", "شخص", "طريقه",
}


def _extract_markers(question: str) -> tuple[str, ...]:
    markers: list[str] = []
    for match in _MARKER_RE.finditer(question or ""):
        marker = match.group(0).lower()
        if marker not in markers:
            markers.append(marker)
    return tuple(markers)


def _marker_parts(marker: str) -> tuple[str, ...]:
    return tuple(part for part in re.split(r"[-_]+", marker) if part)


def marker_matches_text(marker: str, norm_text: str) -> bool:
    """Match an explicit ASCII marker as a whole token or all of its parts."""
    if marker in norm_text:
        return True
    parts = _marker_parts(marker)
    return bool(parts) and all(
        re.search(rf"(?<![a-z0-9_]){re.escape(part)}(?![a-z0-9_])", norm_text) for part in parts
    )


@dataclass(frozen=True)
class QuestionTerms:
    entity_terms: tuple[str, ...] = ()
    claim_terms: tuple[str, ...] = ()
    location_terms: tuple[str, ...] = ()
    markers: tuple[str, ...] = ()
    subject_terms: tuple[str, ...] = ()
    relation_terms: tuple[str, ...] = ()
    disjunction_groups: tuple[tuple[str, ...], ...] = ()

    @property
    def has_specific_terms(self) -> bool:
        return bool(
            self.entity_terms
            or self.claim_terms
            or self.markers
            or self.relation_terms
        )


_DISJUNCTION_CONJUNCTIONS = frozenset({"او", "ولا", "or"})


_MEDICAL_CONTEXT_PREDECESSORS = frozenset({
    "كليه", "مجال", "قطاع", "علم", "تخصص", "دراسه", "مهنه", "اخبار",
    "وزاره", "دكتور", "استاذ", "طالب", "طلاب", "بشري", "بيطري", "شرعي",
    "اسنان", "اطفال", "باطنه", "جراحه", "نقابه",
})


def extract_question_terms(question: str, extra_terms: Iterable[str] = ()) -> QuestionTerms:
    """Extract meaningful entity/claim stems from a question.

    Locations stay in ``entity_terms`` because they are part of what the answer
    must cover. They are also exposed separately so callers can decide whether a
    location was an actual news filter.
    """
    converted_question = detect_and_convert_english_keyboard_arabic(question or "")
    markers = _extract_markers(converted_question)
    verification_places = location_verification_places(converted_question)
    text = _MARKER_RE.sub(" ", converted_question)
    entities: list[str] = []
    claims: list[str] = []
    locations: list[str] = []
    disjunction_pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    previous_norm = ""
    last_extracted_term: str | None = None
    last_extracted_was_location = False
    pending_disjunction_left: str | None = None

    for token_idx, raw in enumerate(_WORD_RE.findall(text)):
        raw_norm = _ARABIC_PUNCTUATION_RE.sub("", normalize_text(raw)).strip(
            "؟?،,.:;!«»\"'()[]{}"
        )
        stem = _strip_affixes(raw)
        prev_token = previous_norm
        after_locative_cue = previous_norm in _NORMALIZED_LOCATIVE_CUES
        if raw_norm in _DISJUNCTION_CONJUNCTIONS and last_extracted_term and not last_extracted_was_location:
            pending_disjunction_left = last_extracted_term
            previous_norm = raw_norm
            continue
        previous_norm = raw_norm
        if not stem or len(stem) < 2 or stem.isdigit():
            continue
        # Bare "طب" in Egyptian Arabic is almost always the conversational opener
        # ("طب في حوادث جديدة؟" = "well, are there new accidents?"), whereas
        # medical queries use "الطب" or follow medical nouns ("كلية طب").
        if raw_norm == "طب" and (
            token_idx == 0 or _strip_affixes(prev_token) not in _MEDICAL_CONTEXT_PREDECESSORS
        ):
            continue
        if (
            _ISO_DATE_RE.match(raw_norm)
            or _YEAR_RE.match(raw_norm)
            or stem in _DATE_MONTH_STEMS
            or raw_norm in _DATE_MONTH_STEMS
        ):
            pending_disjunction_left = None
            continue
        if _is_stopword_or_generic_token(raw_norm, stem):
            continue
        if stem in seen:
            continue
        seen.add(stem)
        match_stem = _stem_match_suffix(stem)
        is_claim = (
            stem in _NORMALIZED_CLAIM_STEMS
            or match_stem in _NORMALIZED_CLAIM_STEMS
        )
        if is_claim:
            claims.append(match_stem)
        else:
            entities.append(match_stem)
        # Keep place terms separate so each usable item can be required to
        # mention the place. Exclude common "بال*" adverbs/nouns (بالفعل, بالدولار,
        # بالكامل, بالقانون) so they are never misclassified as required locations.
        is_location = (
            raw_norm in _NORMALIZED_GOVERNORATES
            or stem in _STEMMED_GOVERNORATES
            or stem in _EXPLICIT_COUNTRY_LOCATION_STEMS
            or (after_locative_cue and not is_claim and match_stem not in _NON_LOCATION_BI_STEMS)
            or (
                raw_norm.startswith("بال")
                and not is_claim
                and match_stem not in _NON_LOCATION_BI_STEMS
                and stem not in _NON_LOCATION_BI_STEMS
            )
        ) and match_stem not in _NON_LOCATION_EVENT_STEMS
        if is_location and match_stem not in locations:
            locations.append(match_stem)

        if pending_disjunction_left and not is_location and match_stem != pending_disjunction_left:
            disjunction_pairs.append((pending_disjunction_left, match_stem))
        pending_disjunction_left = None
        last_extracted_term = match_stem
        last_extracted_was_location = bool(is_location)

    for raw in extra_terms:
        raw_norm = _ARABIC_PUNCTUATION_RE.sub("", normalize_text(str(raw))).strip(
            "؟?،,.:;!«»\"'()[]{}"
        )
        stem = _strip_affixes(str(raw))
        if not stem or len(stem) < 2 or stem.isdigit() or stem in seen:
            continue
        if (
            _ISO_DATE_RE.match(raw_norm)
            or _YEAR_RE.match(raw_norm)
            or stem in _DATE_MONTH_STEMS
            or raw_norm in _DATE_MONTH_STEMS
        ):
            continue
        # Extra terms are explicitly requested by the caller; do not drop them
        # through stopword/generic filtering.
        pass
        seen.add(stem)
        match_stem = _stem_match_suffix(stem)
        if stem in _NORMALIZED_CLAIM_STEMS or match_stem in _NORMALIZED_CLAIM_STEMS:
            claims.append(match_stem)
        else:
            entities.append(match_stem)
        if raw_norm in _NORMALIZED_GOVERNORATES or stem in _STEMMED_GOVERNORATES:
            locations.append(match_stem)

    # Merge chained disjunctions ("A أو B أو C") into one tuple.
    merged_groups: list[list[str]] = []
    for left, right in disjunction_pairs:
        merged = False
        for grp in merged_groups:
            if left in grp or right in grp:
                if left not in grp:
                    grp.append(left)
                if right not in grp:
                    grp.append(right)
                merged = True
                break
        if not merged:
            merged_groups.append([left, right])

    # Drop tokens that appeared *only* as a yes/no geographic-verification
    # hypothesis ("وهل يقع في أسوان؟") when another concrete subject/entity
    # exists in the question, so retrieval finds the real subject and can
    # confirm or refute the hypothesized location from evidence.
    if verification_places:
        remaining_entities = [e for e in entities if e not in verification_places]
        if remaining_entities or claims or markers:
            entities = remaining_entities
            locations = [loc for loc in locations if loc not in verification_places]

    return QuestionTerms(
        entity_terms=tuple(entities),
        claim_terms=tuple(claims),
        location_terms=tuple(locations),
        markers=markers,
        subject_terms=_subject_terms_from_entities(entities),
        relation_terms=relation_terms_for_text(converted_question),
        disjunction_groups=tuple(tuple(g) for g in merged_groups),
    )


_COLLOQUIAL_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "دهب": ("ذهب",),
    "ذهب": ("دهب",),
    "فلوس": ("اموال", "جنيه"),
    "عربيه": ("سياره",),
    "عربيات": ("سيارات",),
    "ميه": ("مياه",),
    "نور": ("كهرباء",),
    "اسعار": ("سعر",),
    "سعر": ("اسعار",),
}


def _single_term_in_text(term: str, norm_text: str) -> bool:
    if re.fullmatch(r"[a-z0-9_-]+", term):
        return bool(re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", norm_text))
    if len(term) <= 4:
        # Allow the common sound masculine plural (مصنع/مصنعين) without
        # weakening whole-word matching for ordinary four-letter terms.
        return bool(re.search(
            rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(term)}(?:ين|ون)?(?![\w])",
            norm_text,
        ))
    return term in norm_text


def _term_in_text(term: str, norm_text: str) -> bool:
    if not term or not norm_text:
        return False
    if _single_term_in_text(term, norm_text):
        return True
    # Arabic conjunction "و" attaches directly to indefinite/foreign proper nouns
    # (e.g. "وسيميوني" -> "سيميوني", "وميسي" -> "ميسي"). Match the stripped 4+ char
    # base at a word boundary without weakening short roots.
    if len(term) >= 5 and term[0] == "و" and re.fullmatch(r"[\u0621-\u064A]+", term):
        base = term[1:]
        if re.search(rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(base)}(?![\w])", norm_text):
            return True
    for alias in _COLLOQUIAL_EQUIVALENTS.get(term, ()):
        if _single_term_in_text(alias, norm_text):
            return True
    for variant in arabic_morphological_variants(term):
        if _single_term_in_text(variant, norm_text):
            return True
    return False


_FINANCIAL_INSTITUTION_LOCATION_PREFIXES = frozenset({
    "بنك", "البنك", "وبنك", "ببنك", "لبنك", "كبنك",
    "مصرف", "المصرف", "ومصرف", "بمصرف", "لمصرف",
})

# "الأهلي" is both Egypt's largest football club and the name of several banks
# and foreign clubs. When the question is about the club, bank and foreign-club
# references must not satisfy the entity coverage requirement.
_NONCLUB_AHLY_PHRASE_RE = re.compile(
    r"(?:ال)?(?:بنك|مصرف|فروع\s+بنك)\s+(?:ال)?اهلي(?:\s+المصري)?"
)
_FOREIGN_AHLY_CLUB_RE = re.compile(
    r"(?:شباب\s+)?(?:ال)?اهلي\s+(?:السعودي|القطري|الليبي|الاماراتي|البحريني|الاردني|بنغازي|طرابلس|جده|دبي)"
)


def _question_is_about_ahly_club(question: str) -> bool:
    norm = normalize_text(question or "")
    if not norm or "اهلي" not in norm:
        return False
    if any(term in norm for term in ("بنك", "مصرف", "بنوك", "مصارف")):
        return False
    if any(term in norm for term in ("السعودي", "القطري", "الليبي", "الاماراتي", "بنغازي", "طرابلس")):
        return False
    return True


def _strip_nonclub_ahly_references(text: str) -> str:
    normalized = normalize_text(str(text or ""))
    return _FOREIGN_AHLY_CLUB_RE.sub(
        " ", _NONCLUB_AHLY_PHRASE_RE.sub(" ", normalized)
    )


# A foreign-country name close to the requested event term is a strong signal
# that the video title is about an event abroad, not the Egyptian location the
# user asked about ("المنيا 40°C والصين تواجه إعصار دولفين"). The title is used
# only to reject a candidate, never to satisfy evidence coverage.
_FOREIGN_EVENT_COUNTRY_TERMS: tuple[str, ...] = tuple(
    normalize_text(term)
    for term in (
        "الصين", "العراق", "السعوديه", "السعودية", "غزه", "غزة", "فلسطين",
        "سوريا", "لبنان", "الاردن", "الأردن", "الكويت", "قطر", "الامارات",
        "الإمارات", "البحرين", "عمان", "اليمن", "السودان", "ليبيا", "تونس",
        "الجزائر", "المغرب", "امريكا", "أمريكا", "فرنسا", "بريطانيا",
        "تركيا", "ايران", "إيران", "روسيا", "اوكرانيا", "أوكرانيا",
        "اليابان", "الهند", "باكستان", "افغانستان", "أفغانستان",
    )
)


def _nearest_term_distance(text: str, term: str, position: int) -> int | None:
    distances = [
        abs(match.start() - position)
        for match in _occurrence_pattern(term).finditer(text)
    ]
    return min(distances) if distances else None


def _youtube_foreign_event_title_mismatch(
    item: Mapping[str, Any],
    terms: QuestionTerms,
) -> bool:
    """True when a YouTube title attributes the asked event to a foreign country.

    Only titles with both the requested claim and a foreign country marker are
    considered. If the foreign country is closer to the claim than the asked
    Egyptian location, the video is about that foreign event.
    """
    if item.get("source_type") != "youtube":
        return False
    if not terms.location_terms:
        return False
    tracked_terms = tuple(
        dict.fromkeys(
            (*terms.claim_terms, *terms.subject_terms, *terms.entity_terms)
        )
    )
    event_terms = tuple(
        term for term in tracked_terms if term not in terms.location_terms
    )
    if not event_terms:
        return False
    title = normalize_text(str(item.get("title") or ""))
    if not title:
        return False
    total_hits = 0
    foreign_hits = 0
    for claim in event_terms:
        for match in _occurrence_pattern(claim).finditer(title):
            total_hits += 1
            foreign_distance = min(
                (
                    distance
                    for country in _FOREIGN_EVENT_COUNTRY_TERMS
                    if (distance := _nearest_term_distance(title, country, match.start()))
                    is not None
                ),
                default=None,
            )
            local_distance = min(
                (
                    distance
                    for location in terms.location_terms
                    if (distance := _nearest_term_distance(title, location, match.start()))
                    is not None
                ),
                default=None,
            )
            if foreign_distance is not None and (
                local_distance is None or foreign_distance < local_distance
            ):
                foreign_hits += 1
    return total_hits > 0 and foreign_hits == total_hits


def _location_term_in_text(term: str, norm_text: str, question_norm: str = "") -> bool:
    """Return True only when the location is not merely a reference area or bank name.

    A phrase such as "غلاف غزة" names the Gaza envelope, not Gaza, and
    "بنك الإسكندرية" / "بنك القاهرة" names a nationwide bank rather than local
    governorate news. If the *question* itself asks about the qualifier or bank,
    the qualified phrase is accepted.
    """
    if not term or not norm_text:
        return False
    if len(term) <= 4:
        pattern = rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(term)}(?![\w])"
    else:
        pattern = re.escape(term)
    question_asks_bank = any(w in (question_norm or "") for w in ("بنك", "بنوك", "مصرف", "مصارف"))
    for match in re.finditer(pattern, norm_text):
        tok_start = match.start()
        while tok_start > 0 and not norm_text[tok_start - 1].isspace():
            tok_start -= 1
        prefix_words = norm_text[:tok_start].split()[-2:]
        if (
            not question_asks_bank
            and prefix_words
            and prefix_words[-1] in _FINANCIAL_INSTITUTION_LOCATION_PREFIXES
        ):
            continue
        qualified = False
        for prefix in reversed(prefix_words):
            if prefix not in _LOCATION_QUALIFIER_CUES:
                continue
            core = re.sub(r"^[وفبكل]", "", prefix)
            # The question may explicitly ask about the qualified area.
            if (
                prefix not in question_norm
                and core not in question_norm
            ):
                qualified = True
            break
        if not qualified:
            return True
    return False


@dataclass(frozen=True)
class Coverage:
    entity_coverage: float = 0.0
    claim_coverage: float = 0.0
    overall: float = 0.0
    matched_entity: tuple[str, ...] = ()
    matched_claim: tuple[str, ...] = ()
    subject_coverage: float = 1.0
    matched_subject: tuple[str, ...] = ()

    @property
    def matched_terms(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (*self.matched_subject, *self.matched_entity, *self.matched_claim)
            )
        )


def _group_adjusted_ratio(
    term_list: tuple[str, ...],
    matched_set: set[str],
    disjunction_groups: tuple[tuple[str, ...], ...],
) -> float:
    """Compute coverage ratio treating each disjunctive ('A أو B') group as one slot."""
    if not term_list:
        return 1.0
    if not disjunction_groups:
        return sum(1 for t in term_list if t in matched_set) / len(term_list)
    consumed: set[str] = set()
    slots_total = 0
    slots_hit = 0
    term_set = set(term_list)
    for grp in disjunction_groups:
        in_list = [t for t in grp if t in term_set and t not in consumed]
        if not in_list:
            continue
        consumed.update(in_list)
        slots_total += 1
        if any(t in matched_set for t in grp):
            slots_hit += 1
    for t in term_list:
        if t in consumed:
            continue
        slots_total += 1
        if t in matched_set:
            slots_hit += 1
    return slots_hit / slots_total if slots_total else 1.0


def term_coverage(text: str, terms: QuestionTerms) -> Coverage:
    norm = normalize_text(text)
    matched_subject = tuple(
        term for term in terms.subject_terms if _term_in_text(term, norm)
    )
    matched_entity = tuple(term for term in terms.entity_terms if _term_in_text(term, norm))
    matched_claim = tuple(term for term in terms.claim_terms if _term_in_text(term, norm))
    all_matched = set(matched_subject) | set(matched_entity) | set(matched_claim)
    groups = terms.disjunction_groups
    subject_cov = _group_adjusted_ratio(terms.subject_terms, all_matched, groups)
    entity_cov = _group_adjusted_ratio(terms.entity_terms, all_matched, groups)
    claim_cov = _group_adjusted_ratio(terms.claim_terms, all_matched, groups)
    combined_terms = tuple(dict.fromkeys((*terms.entity_terms, *terms.claim_terms)))
    overall = _group_adjusted_ratio(combined_terms, all_matched, groups) if combined_terms else 0.0
    return Coverage(
        entity_coverage=round(entity_cov, 4),
        claim_coverage=round(claim_cov, 4),
        overall=round(overall, 4),
        matched_entity=matched_entity,
        matched_claim=matched_claim,
        subject_coverage=round(subject_cov, 4),
        matched_subject=matched_subject,
    )


def _strip_chunk_metadata_headers(chunk: str) -> str:
    """Remove synthetic timestamp/speaker/date/metadata tags before lexical checks."""
    text = _CHUNK_HEADER_TAG_RE.sub("", str(chunk or ""))
    text = _METADATA_HEADER_RE.sub("", text)
    # Generated "الأثر على مصر: ..." boilerplate is impact metadata appended at
    # ingestion, not reported prose; it must never supply rates or claims.
    text = re.sub(r"(?m)^\s*الأثر\s+على\s+مصر\s*:.*$", "", text)
    return text.strip()


def _substantive_item_text(item: Mapping[str, Any]) -> str:
    """Item text with synthetic metadata headers removed from every field."""
    parts: list[str] = []
    if item.get("source_type") != "youtube":
        parts.extend([
            _strip_chunk_metadata_headers(str(item.get("title") or "")),
            _strip_chunk_metadata_headers(str(item.get("summary_generated") or "")),
        ])
    chunks = item.get("chunks") or []
    if isinstance(chunks, (str, bytes)):
        chunks = [chunks]
    parts.extend(_strip_chunk_metadata_headers(str(chunk)) for chunk in chunks)
    return "\n".join(p for p in parts if p)


def _item_text(item: Mapping[str, Any]) -> str:
    # YouTube titles/descriptions are discovery metadata. Only the indexed
    # transcript chunks may count as answer evidence. Synthetic ingestion
    # headers are stripped from every field so metadata can never satisfy
    # entity/claim coverage.
    parts: list[str] = []
    if item.get("source_type") != "youtube":
        parts.extend([
            _strip_chunk_metadata_headers(str(item.get("title") or "")),
            _strip_chunk_metadata_headers(str(item.get("summary_generated") or "")),
        ])
    chunks = item.get("chunks") or []
    if isinstance(chunks, (str, bytes)):
        chunks = [chunks]
    parts.extend(_strip_chunk_metadata_headers(str(chunk)) for chunk in chunks)
    return "\n".join(p for p in parts if p)


def _group_related_chunks(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collectively group ungrouped per-chunk rows that belong to the same video or article."""
    grouped: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        key_id = item.get("article_id") if item.get("article_id") is not None else item.get("source_id")
        if key_id is None:
            grouped.append(dict(item))
            continue
        key = (str(item.get("source_type") or "newspaper"), str(key_id))
        if key not in by_key:
            copy_item = dict(item)
            raw_chunks = copy_item.get("chunks")
            if raw_chunks is None and copy_item.get("chunk_text"):
                copy_item["chunks"] = [copy_item["chunk_text"]]
            elif isinstance(raw_chunks, (str, bytes)):
                copy_item["chunks"] = [str(raw_chunks)]
            else:
                copy_item["chunks"] = list(raw_chunks or [])
            by_key[key] = copy_item
            grouped.append(copy_item)
        else:
            existing = by_key[key]
            extra_chunks = item.get("chunks") or ([item["chunk_text"]] if item.get("chunk_text") else [])
            if isinstance(extra_chunks, (str, bytes)):
                extra_chunks = [str(extra_chunks)]
            for ch in extra_chunks:
                if ch not in existing["chunks"]:
                    existing["chunks"].append(ch)
            if item.get("_timed_chunks"):
                existing.setdefault("_timed_chunks", [])
                existing["_timed_chunks"].extend(item["_timed_chunks"])
    return grouped


def _youtube_collective_window_coherent(
    item: Mapping[str, Any],
    terms: QuestionTerms,
    hard_relations: tuple[str, ...],
    question_norm: str,
    window_ms: int = 180_000,
) -> bool:
    """Prevent long multi-topic videos from stitching unrelated distant segments.

    When a video has timed chunks spanning > 3 minutes and the question asks
    for both a subject and a claim/relation/location, require at least one
    bounded 3-minute window where a subject term co-occurs with the claim,
    relation, or location.
    """
    if item.get("source_type") != "youtube":
        return True
    timed = list(item.get("_timed_chunks") or [])
    if len(timed) < 2:
        return True
    parsed_timed: list[tuple[int, str]] = []
    for entry in timed:
        try:
            text, start_ms, _end_ms = entry
        except (TypeError, ValueError):
            continue
        if start_ms is None:
            continue
        parsed_timed.append((int(start_ms), _strip_chunk_metadata_headers(str(text))))
    if len(parsed_timed) < 2:
        return True
    parsed_timed.sort(key=lambda pair: pair[0])
    if parsed_timed[-1][0] - parsed_timed[0][0] <= window_ms:
        return True
    if not terms.subject_terms or not (terms.claim_terms or hard_relations or terms.location_terms):
        return True

    for i, (start_i, _) in enumerate(parsed_timed):
        win_texts = [t for ts, t in parsed_timed[i:] if ts - start_i <= window_ms]
        win_norm = normalize_text(" ".join(win_texts))
        has_subj = any(_term_in_text(s, win_norm) for s in terms.subject_terms)
        if not has_subj:
            continue
        has_claim = (not terms.claim_terms) or any(_term_in_text(c, win_norm) for c in terms.claim_terms)
        has_rel = (not hard_relations) or all(relation_matches_text(r, win_norm) for r in hard_relations)
        has_loc = (not terms.location_terms) or all(_location_term_in_text(loc, win_norm, question_norm) for loc in terms.location_terms)
        if has_claim and has_rel and has_loc:
            return True
    return False


_PASSING_TEMPORAL_PREPOSITIONS = frozenset({
    "بعد", "قبل", "منذ", "عقب", "اثر", "اثناء", "بالتزامن", "مقارنه", "ايام",
})
_SUBSTANTIVE_EVENT_REPORTING_CUES = (
    "اندلع", "اندلعت", "نشب", "نشبت", "وقع", "وقعت", "اصيب", "اصابات", "اصابه",
    "مصرع", "وفاه", "وفيات", "قتيل", "قتلي", "ضحايا", "ضبط", "القبض",
    "تحقيق", "تحقيقات", "النيابه", "الحمايه المدنيه", "الاطفاء", "الاسعاف",
    "الشرطه", "الامن", "السيطره", "سيطرت", "اخماد", "خسائر", "تلفيات",
    "بلاغ", "معاينه", "اسباب", "تفاصيل", "نتج", "اسفر", "ادي الي",
    "اعلن", "اعلنت", "اكد", "اكدت", "اوضح", "اوضحت", "قررت", "بيان",
    "سجل", "سجلت", "ارتفع", "ارتفعت", "انخفض", "انخفضت", "فاز", "انتهت",
)


_INCIDENT_SPECIFIC_CUES = (
    "اندلع", "اندلعت", "نشب", "نشبت", "اصيب", "اصابات", "اصابه",
    "مصرع", "وفاه", "وفيات", "قتيل", "قتلي", "ضحايا", "جثث", "جثامين",
    "القبض", "تحقيقات", "النيابه", "الحمايه المدنيه", "الاطفاء",
    "الاسعاف", "الهلال الاحمر", "الشرطه", "السيطره", "سيطرت", "اخماد",
    "خسائر", "تلفيات", "بلاغ", "معاينه", "اسفر", "ادي الي", "نيران", "دخان",
    "وقود", "شاحنه", "تصادم", "انهيار",
)


def _whole_cue_in_text(cue: str, text: str) -> bool:
    if not cue or not text:
        return False
    if " " in cue:
        return cue in text
    return bool(re.search(rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(cue)}(?![\w])", text))


def _is_passing_incidental_mention(
    terms: QuestionTerms,
    norm_text: str,
    item: Mapping[str, Any] | None = None,
) -> bool:
    """True when the requested claim/location only appears as a passing reference.

    Catches two general failure modes without hardcoding any place or video:
    1. Every occurrence of the requested claim in the text is preceded by a
       passing temporal/reference marker ('بعد حريق...', 'منذ حادث...',
       'أيام حادثة...') with no whole-word substantive reporting cues within ±140 chars.
    2. A very long video (>= 80 total chunks) where the requested location
       appears in < 2.5% of total chunks AND no local window around those
       location mentions contains at least 2 distinct incident-reporting cues.
    """
    if not norm_text:
        return False
    # A single passing mention inside a very long multi-topic video is not
    # evidence that the video is about the requested entity. The retrieval row
    # reports how many whole-video chunks actually matched (neighbour expansion
    # is excluded), so a 500-chunk talk show cannot satisfy a club/company query
    # with one incidental sentence.
    if item and item.get("source_type") == "youtube":
        total_chunks = int(item.get("total_article_chunks") or 0)
        matched_chunks = int(item.get("matched_chunk_count") or 0)
        tracked_terms = tuple(
            dict.fromkeys((*terms.entity_terms, *terms.subject_terms))
        )
        if (
            total_chunks >= 80
            and tracked_terms
            and matched_chunks > 0
            and (matched_chunks / total_chunks) < 0.025
        ):
            return True
    if not terms.claim_terms:
        # Location/entity-only questions still need reporting, not a bare data
        # list. This is what makes a nationwide weather bulletin say
        # "17 اسوان 25" without actually reporting news about Aswan.
        if not (item and item.get("source_type") == "youtube"):
            return False
        required = tuple(
            dict.fromkeys(
                term
                for term in (*terms.entity_terms, *terms.location_terms)
                if term
            )
        )
        if not required:
            return False
        saw_occurrence = False
        for term in required:
            for match in _occurrence_pattern(term).finditer(norm_text):
                saw_occurrence = True
                if not _is_numeric_list_context(
                    norm_text, match.start(), match.end()
                ):
                    return False
        return saw_occurrence
    # Expand each claim term with its morphological equivalents.
    claim_forms: list[str] = []
    for c in terms.claim_terms:
        if c and c not in claim_forms:
            claim_forms.append(c)
        for v in arabic_morphological_variants(c):
            if v and v not in claim_forms:
                claim_forms.append(v)
    if not claim_forms:
        return False

    total_hits = 0
    temporal_anchor_hits = 0
    local_substantive_hit = False
    for form in claim_forms:
        pattern = (
            rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(form)}(?:ين|ون)?(?![\w])"
            if len(form) <= 5
            else re.escape(form)
        )
        for m in re.finditer(pattern, norm_text):
            total_hits += 1
            prior_words = norm_text[: m.start()].split()[-2:]
            if prior_words and prior_words[-1] in _PASSING_TEMPORAL_PREPOSITIONS:
                temporal_anchor_hits += 1
            win_start = max(0, m.start() - 140)
            win_end = min(len(norm_text), m.end() + 140)
            local_window = norm_text[win_start:win_end]
            if any(_whole_cue_in_text(cue, local_window) for cue in _SUBSTANTIVE_EVENT_REPORTING_CUES):
                local_substantive_hit = True

    if total_hits > 0 and temporal_anchor_hits >= total_hits and not local_substantive_hit:
        return True

    # Video-level topical density check: count chunks that ACTUALLY mention the
    # requested location (immune to neighbor-chunk expansion) against total video chunks.
    if item and item.get("source_type") == "youtube" and terms.location_terms:
        total_chunks = int(item.get("total_article_chunks") or 0)
        raw_chunks = item.get("chunks") or []
        if isinstance(raw_chunks, (str, bytes)):
            raw_chunks = [str(raw_chunks)]
        loc_chunk_hits = 0
        for ch in raw_chunks:
            ch_norm = normalize_text(_strip_chunk_metadata_headers(str(ch)))
            if any(_location_term_in_text(loc, ch_norm) for loc in terms.location_terms):
                loc_chunk_hits += 1
        if total_chunks >= 80 and (loc_chunk_hits / max(1, total_chunks)) < 0.025:
            distinct_cues: set[str] = set()
            for loc in terms.location_terms:
                loc_pat = (
                    rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(loc)}(?![\w])"
                    if len(loc) <= 4
                    else re.escape(loc)
                )
                for m in re.finditer(loc_pat, norm_text):
                    w = norm_text[max(0, m.start() - 140): min(len(norm_text), m.end() + 140)]
                    for cue in _INCIDENT_SPECIFIC_CUES:
                        if _whole_cue_in_text(cue, w):
                            distinct_cues.add(cue)
            if len(distinct_cues) < 2:
                return True

    return False


# --- Negative / absence-only mentions --------------------------------------
# A source that says "there is no news about X" does not report news about X.
# These cues are generic Arabic negation patterns; they are only applied when
# every occurrence of the requested subject/location sits inside such a phrase.
_ABSENCE_CUE_RE = re.compile(
    r"(?:لا|لم|لن)\s+(?:توجد|يوجد|تتوفر|يتوفر|تتوافر|يتوافر|يتم|تم|"
    r"يذكر|تذكر|نذكر|يتضمن|تتضمن|يتناول|تتناول|يتطرق|تتطرق|"
    r"يقدم|تقدم|يعرض|تعرض|يغطي|تغطي|ورد|ترد|نجد|نعثر|يعثر|وجدنا|عثرنا)"
    r"|ليس\s+(?:هناك|هنا|فيها|فيه)"
    r"|ما\s+(?:فيش|في|هناك|يوجد|توجد|ورد|وردت)"
)
_ABSENCE_TOPIC_NOUNS = (
    "اخبار", "معلومات", "تفاصيل", "تغطيه", "تغطية", "اشاره", "ذكر",
    "حديث", "بيانات", "توضيح", "محتوي", "محتوى",
)
_ABSENCE_SOURCE_NOUNS = (
    "فيديو", "مقطع", "تقرير", "مقاله", "مقال", "مصدر", "مصادر",
    "نشره", "برنامج", "حلقه",
)
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!؟?\n]")


def _is_numeric_list_context(text: str, start: int, end: int) -> bool:
    """True when a term sits inside a bare numeric list, not a news sentence.

    Weather bulletins often read a list such as "17 اسوان 25، 14". A location
    in that list is a data point, not reporting about the place. Counting
    digits against Arabic letters keeps a real sentence with casualty figures
    ("مصرع 3 وإصابة 5 في حادث بأسوان") on the substantive side.
    """
    left = max(
        (
            text.rfind(sep, max(0, start - 60), start)
            for sep in ("،", ",", ".", "\n", "؛", ";")
        ),
        default=-1,
    )
    right_candidates = [
        pos
        for sep in ("،", ",", ".", "\n", "؛", ";")
        if (pos := text.find(sep, end, end + 60)) != -1
    ]
    right = min(right_candidates) if right_candidates else min(len(text), end + 60)
    clause = text[left + 1:right]
    digits = sum(ch.isdigit() for ch in clause)
    letters = sum("\u0600" <= ch <= "\u06ff" for ch in clause)
    return digits >= 2 and letters > 0 and digits >= letters * 0.5


def _clause_prefix(text: str, start: int, max_chars: int = 180) -> str:
    boundary = max(
        (text.rfind(ch, 0, start) for ch in ".!؟?\n"),
        default=-1,
    )
    return text[max(boundary + 1, start - max_chars):start]


def _clause_suffix(text: str, end: int, max_chars: int = 120) -> str:
    match = _SENTENCE_BOUNDARY_RE.search(text, end, end + max_chars)
    stop = match.start() if match else min(len(text), end + max_chars)
    return text[end:stop]


def _occurrence_is_absence_context(text: str, start: int, end: int) -> bool:
    for window in (_clause_prefix(text, start), _clause_suffix(text, end)):
        if not _ABSENCE_CUE_RE.search(window):
            continue
        if any(noun in window for noun in (*_ABSENCE_TOPIC_NOUNS, *_ABSENCE_SOURCE_NOUNS)):
            return True
    return False


def _occurrence_pattern(term: str) -> re.Pattern[str]:
    forms: list[str] = [term]
    forms.extend(arabic_morphological_variants(term))
    forms.extend(_COLLOQUIAL_EQUIVALENTS.get(term, ()))
    unique = [form for form in dict.fromkeys(forms) if form]
    alternatives = "|".join(
        re.escape(form) for form in sorted(unique, key=len, reverse=True)
    )
    if len(term) <= 4:
        return re.compile(
            rf"(?<![\w])(?:[وفبلك])?(?:ال)?(?:{alternatives})(?:ين|ون)?(?![\w])"
        )
    return re.compile(rf"(?:{alternatives})")


def _is_absence_only_mention(terms: QuestionTerms, norm_text: str) -> bool:
    """True when the requested subject/location appears only inside 'no news' phrasing."""
    required = tuple(
        dict.fromkeys(
            term
            for term in (*terms.entity_terms, *terms.location_terms)
            if term and term not in terms.claim_terms
        )
    )
    if not required or not norm_text:
        return False
    total_occurrences = 0
    absence_occurrences = 0
    for term in required:
        for match in _occurrence_pattern(term).finditer(norm_text):
            total_occurrences += 1
            if _occurrence_is_absence_context(norm_text, match.start(), match.end()):
                absence_occurrences += 1
    return total_occurrences > 0 and absence_occurrences == total_occurrences


# --- Detail questions and incident reporting -------------------------------
_DETAIL_REQUEST_RE = re.compile(
    r"(?:^|\s)(?:تفاصيل|ملابسات|اسباب|تطورات|ماذا\s+حدث|ماذا\s+وقع|"
    r"كيف\s+حدث|كيف\s+وقع|حقيقه)(?:$|\s)"
)
_INCIDENT_CLAIM_WORDS = (
    "حريق", "حرائق", "حادث", "حادثه", "حوادث", "انفجار", "انفجارات",
    "تصادم", "انهيار", "انهيارات", "غرق", "سيول", "سيل", "امطار",
    "زلزال", "زلازل", "جريمه", "جرائم", "مقتل", "وفاه", "وفيات",
    "اصابه", "اصابات", "قتل", "هجوم", "قصف", "اغتيال", "انتحار",
)
_INCIDENT_CLAIM_STEMS = frozenset(normalize_text(word) for word in _INCIDENT_CLAIM_WORDS)
_STRONG_INCIDENT_REPORT_CUES = (
    "اندلع", "اندلعت", "نشب", "نشبت", "اخماد", "اخمد", "اخمدت",
    "سيطره", "سيطرت", "تحقيق", "تحقيقات", "النيابه", "الحمايه المدنيه",
    "الاطفاء", "الاسعاف", "بلاغ", "معاينه", "اسفر", "ادي الي",
    "نيران", "دخان", "تصادم", "اصطدام", "انهيار", "خسائر", "تلفيات",
    "ضبط", "القبض", "اصيب", "اصيبت", "اصابات", "مصرع", "قتيل", "قتلي",
    "ضحايا", "جثث", "جثامين", "اخلاء", "انقاذ", "انتشال", "حادث", "حادثه",
)


def _is_incident_claim(term: str) -> bool:
    return normalize_text(term) in _INCIDENT_CLAIM_STEMS


def _has_substantive_incident_report(norm_text: str) -> bool:
    return any(
        _whole_cue_in_text(cue, norm_text)
        for cue in _STRONG_INCIDENT_REPORT_CUES
    )


# --- Transfer claims must belong to the asked person ------------------------
_TRANSFER_CLAIM_FORMS: dict[str, tuple[str, ...]] = {
    "انتقال": (
        "انتقال", "انتقل", "ينتقل", "تنتقل", "منتقل", "انتقاله", "انتقالها",
    ),
    "ضم": ("ضم", "يضم", "تضم", "ضمه", "ضمها", "لضم", "بضم"),
    "تعاقد": ("تعاقد", "يتعاقد", "تتعاقد", "تعاقدت", "تعاقدوا"),
    "صفقه": ("صفقه", "صفقات"),
    "رحيل": ("رحيل", "رحل", "يرحل", "ترحل", "رحيله", "رحيلها"),
}
_NORMALIZED_TRANSFER_FORMS = {
    normalize_text(claim): tuple(normalize_text(form) for form in forms)
    for claim, forms in _TRANSFER_CLAIM_FORMS.items()
}


def _adjacent_subject_pair(
    question: str,
    subject_terms: tuple[str, ...],
) -> tuple[str, str] | None:
    """Return an adjacent two-token subject pair, usually a person's full name."""
    if len(subject_terms) < 2:
        return None
    subject_set = set(subject_terms)
    stems = [
        _stem_match_suffix(_strip_affixes(token))
        for token in _WORD_RE.findall(normalize_text(question))
    ]
    for index in range(len(stems) - 1):
        if stems[index] in subject_set and stems[index + 1] in subject_set:
            return stems[index], stems[index + 1]
    return None


def _transfer_claim_bound_to_subject(
    question: str,
    terms: QuestionTerms,
    norm_text: str,
) -> bool:
    """True when the asked person is close to the transfer claim occurrence.

    A transfer article can mention the asked person merely as someone who
    contacted another player. Requiring the person's adjacent name pair (for
    example "محمد صلاح") within a small token window of the transfer word
    rejects that case without needing a named-entity model.
    """
    claimed_forms: set[str] = set()
    for claim in terms.claim_terms:
        claimed_forms.update(_NORMALIZED_TRANSFER_FORMS.get(normalize_text(claim), ()))
    if not claimed_forms:
        return True
    pair = _adjacent_subject_pair(question, terms.subject_terms)
    if pair is None:
        return True
    tokens = [
        _stem_match_suffix(_strip_affixes(token))
        for token in _WORD_RE.findall(norm_text)
    ]
    claim_positions = [
        index for index, token in enumerate(tokens) if token in claimed_forms
    ]
    if not claim_positions:
        return True
    first, second = pair
    pair_positions = [
        index
        for index in range(len(tokens) - 1)
        if (tokens[index], tokens[index + 1]) in ((first, second), (second, first))
    ]
    if not pair_positions:
        return False
    for claim_index in claim_positions:
        for pair_index in pair_positions:
            distance = min(
                abs(claim_index - pair_index),
                abs(claim_index - (pair_index + 1)),
            )
            if distance <= 4:
                return True
    return False


_SENSATIONAL_TABLOID_YOUTUBE_MARKERS: tuple[str, ...] = tuple(    normalize_text(term)
    for term in (
        "امسك اعصابك", "النهايه هتصدمك", "النهايه النهارده هتصدمك",
        "والنهايه ابكت", "ابكت رجال الطب الشرعي", "ابكت الجميع", "ابكت القاضي",
        "بكاء مصر كلها", "مؤامره شيطانيه", "الكارثه اللي اتنفذت بدم بارد",
        "مفاجاه تهز مصر", "كارثه تهز مصر", "اصل الحكايه",
        "تبادل الزوجات", "العلاقه المحرمه", "اهات وهمهمه",
    )
)


_CLICKBAIT_SHOCK_HOOK_RE = re.compile(
    r"(?:لن|مش\s*هت|ما\s*ت)(?:صدق|تصدق)\s+(?:ما|اللي)\s+(?:حدث|حصل)"
    r"|(?:وال)?نهاي[ةه]\s+(?:صادم|مفاجئ|مروع|ابكت|أبكت|هتصدم|تصدم)"
    r"|(?:ابكت|أبكت|صدمت|هزت)\s+(?:الجميع|مصر\s+كلها|العالم|القاضي|الشارع|الملايين|رجال\s+الطب)"
)
_CLICKBAIT_MELODRAMA_RE = re.compile(
    r"(?:بكاء|صراخ|فضيح[ةه]|مؤامر[ةه])\s+(?:مصر\s+كلها|العالم\s+كله|الجميع|مدوي[ةه]|شيطاني[ةه])"
    r"|(?:اصل\s+الحكاي[ةه]|قصص\s+واقعي[ةه]|حكايات\s+واقعي[ةه]|اسرار\s+وحكايات)"
)
# Tabloid channels insert Arabic tatweel + space ("الاعـ ـدام", "القـ ـتل") to
# evade platform demonetization; legitimate news outlets never obfuscate words.
_TATWEEL_OBFUSCATION_RE = re.compile(r"[\u0621-\u064A]\u0640+\s+\u0640*[\u0621-\u064A]")
_CLICKBAIT_EMOJI_RE = re.compile(r"[😱🤯😭🔥🚨💥🤩💀😳🥵🔞]")
_CLICKBAIT_VIRAL_HASHTAG_RE = re.compile(
    r"#(?:اكسبلور|explore|foryou|fyp|viral|قصص|حكايات|فضائح|صدمة|ترند_اليوم)\b",
    re.IGNORECASE,
)


def youtube_clickbait_risk_score(
    title: str = "",
    channel: str = "",
    text: str = "",
) -> float:
    """Estimate sensational/tabloid clickbait risk (0.0..1.0) using structural + lexical cues.

    Combines explicit tabloid markers with language-level structural patterns
    (shock-hook phrasing, tatweel word obfuscation, melodrama/storytelling framing,
    excessive shock emoji/punctuation density, and viral hashtag stuffing) so
    unseen tabloid channels are caught without relying on a closed phrase list.
    """
    raw_title = str(title or "")
    raw_meta = f"{raw_title} {channel or ''}"
    combined = normalize_text(f"{raw_meta} {text or ''}")
    score = 0.0
    if any(marker and marker in combined for marker in _SENSATIONAL_TABLOID_YOUTUBE_MARKERS):
        score += 0.75
    if _CLICKBAIT_SHOCK_HOOK_RE.search(combined):
        score += 0.45
    if _CLICKBAIT_MELODRAMA_RE.search(combined):
        score += 0.40
    if _TATWEEL_OBFUSCATION_RE.search(raw_title):
        score += 0.35
    if len(_CLICKBAIT_EMOJI_RE.findall(raw_title)) >= 3 or len(re.findall(r"[!؟?]{2,}", raw_title)) >= 2:
        score += 0.25
    if _CLICKBAIT_VIRAL_HASHTAG_RE.search(raw_meta):
        score += 0.25
    return round(min(1.0, score), 4)


def is_sensational_tabloid_youtube_text(
    title: str = "",
    channel: str = "",
    text: str = "",
) -> bool:
    """True when YouTube title/channel/transcript matches sensational clickbait storytelling."""
    return youtube_clickbait_risk_score(title=title, channel=channel, text=text) >= 0.65


def _is_sensational_tabloid_youtube(item: Mapping[str, Any]) -> bool:
    """Reject sensational clickbait / fictional storytelling YouTube videos as news evidence."""
    if item.get("source_type") != "youtube":
        return False
    return is_sensational_tabloid_youtube_text(
        title=str(item.get("title") or ""),
        channel=str(item.get("source_name") or ""),
        text=_item_text(item),
    )


_GAMING_NON_NEWS_YOUTUBE_MARKERS: tuple[str, ...] = tuple(
    normalize_text(term)
    for term in (
        "efootball", "efootballmobile", "pes20", "pes 20", "fc 24", "fc 25",
        "fc 26", "fc24", "fc25", "fc26", "fifa", "pubg", "fortnite",
        "minecraft", "gta", "gameplay", "تفتيح بكجات", "تجربه بطاقه",
        "تجربة بطاقة", "تجربه الاسطوره", "تجربة الاسطورة", "فيفا", "بيس",
        "ببجي", "فورتنايت", "ماينكرافت",
    )
)


def is_gaming_non_news_youtube_text(
    title: str = "",
    channel: str = "",
    text: str = "",
    question: str = "",
) -> bool:
    """True when YouTube content is a video-game clip unrelated to a news question."""
    norm_q = normalize_text(question or "")
    if any(marker in norm_q for marker in _GAMING_NON_NEWS_YOUTUBE_MARKERS) or any(
        w in norm_q for w in ("لعبه", "العاب", "بلايستيشن", "جيمينج", "gaming")
    ):
        return False
    combined = normalize_text(f"{title or ''} {channel or ''} {text or ''}")
    return any(marker and marker in combined for marker in _GAMING_NON_NEWS_YOUTUBE_MARKERS)


def _item_passes_quality_check(item: Mapping[str, Any], question: str = "") -> bool:
    """Reject degenerate, repetitive, corrupted, tabloid-clickbait, gaming, or empty YouTube transcripts."""
    if item.get("source_type") != "youtube":
        return True
    if _is_sensational_tabloid_youtube(item):
        return False
    if is_gaming_non_news_youtube_text(
        title=str(item.get("title") or ""),
        channel=str(item.get("source_name") or ""),
        text=_item_text(item),
        question=question,
    ):
        return False
    text = _item_text(item).strip()
    if not text:
        return False
    try:
        from src.public_transcript_pipeline import transcript_quality_issue
        issue = transcript_quality_issue(text)
        if issue is not None:
            return False
    except Exception:
        pass
    try:
        from src.transcript_validation import transcript_excerpt_quality_issue
        raw_chunks = item.get("chunks") or []
        if isinstance(raw_chunks, (str, bytes)):
            raw_chunks = [str(raw_chunks)]
        cleaned_chunks = [
            _strip_chunk_metadata_headers(str(c))
            for c in raw_chunks
            if _strip_chunk_metadata_headers(str(c))
        ]
        # Evaluate collectively: a video is usable if the combined transcript has
        # enough coherent content and at least one chunk is free of ASR corruption.
        if cleaned_chunks:
            combined_issue = transcript_excerpt_quality_issue(
                " ".join(cleaned_chunks),
                min_words=4,
                require_complete_clause=False,
            )
            any_clean_chunk = any(
                transcript_excerpt_quality_issue(
                    chunk, min_words=4, require_complete_clause=False
                ) is None
                for chunk in cleaned_chunks
            )
            if combined_issue is not None and not any_clean_chunk:
                return False
    except Exception:
        pass
    return True


def _item_matches_explicit_year(item: Mapping[str, Any], question: str) -> bool:
    """When the question explicitly asks about a standalone 4-digit year (e.g. 'ميزانية 2024')
    and the item carries a ``published_at`` date from a different year without mentioning
    the requested year in text, reject it as a temporal mismatch."""
    raw_q = str(question or "")
    # Full calendar dates (YYYY-MM-DD or "D Month YYYY") are filtered by the retrieval date window.
    if re.search(r"\b(?:19|20)\d{2}-\d{1,2}-\d{1,2}\b", raw_q):
        return True
    explicit_years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", raw_q)
    if not explicit_years:
        return True
    pub = str(item.get("published_at") or "").strip()
    if not pub:
        return True
    text = _item_text(item)
    return any((yr in pub) or (yr in text) for yr in explicit_years)


@dataclass
class EvidenceAssessment:
    sufficient: bool
    reason: str
    confidence: float = 0.0
    usable_items: list[dict[str, Any]] = field(default_factory=list)
    matched_terms: list[str] = field(default_factory=list)
    terms: QuestionTerms = field(default_factory=QuestionTerms)
    best_coverage: Coverage = field(default_factory=Coverage)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sufficient": self.sufficient,
            "reason": self.reason,
            "confidence": round(float(self.confidence), 4),
            "matched_terms": list(self.matched_terms),
            "entity_terms": list(self.terms.entity_terms),
            "claim_terms": list(self.terms.claim_terms),
            "subject_terms": list(self.terms.subject_terms),
            "relation_terms": list(self.terms.relation_terms),
            "markers": list(self.terms.markers),
            "usable_items": len(self.usable_items),
        }


def _required_institution_terms(question: str, terms: QuestionTerms) -> tuple[str, ...]:
    """Return institution words the evidence must actually mention.

    A question about an embassy, ministry, company, or similar institution asks
    for that institution's position or action. A related story that mentions
    only the surrounding topic (for example Gaza and a ceasefire) is not evidence
    for the institution's stance. This is a generic institution rule; it does
    not depend on a particular country, city, or named entity.
    """
    norm_question = normalize_text(question)
    entity_terms = set(terms.entity_terms)
    required: list[str] = []
    for word in _NORMALIZED_INSTITUTION_WORDS:
        if not word or word not in norm_question:
            continue
        for part in word.split():
            stem = _strip_affixes(part)
            if stem in entity_terms and stem not in required:
                required.append(stem)
    return tuple(required)


def _apply_ignored_terms(terms: QuestionTerms, ignored_terms: Iterable[str]) -> QuestionTerms:
    ignored = {_strip_affixes(str(term)) for term in ignored_terms}
    ignored.discard("")
    if not ignored:
        return terms
    # Never strip a term that participates in an explicit disjunction ("حوادث أو حرائق")
    # or an active incident/claim term when the user also asked about a specific entity/location.
    protected: set[str] = set()
    for grp in terms.disjunction_groups:
        protected.update(grp)
    if terms.entity_terms or terms.location_terms:
        protected.update(terms.claim_terms)
    effective_ignored = ignored - protected
    if not effective_ignored:
        return terms
    return QuestionTerms(
        entity_terms=tuple(term for term in terms.entity_terms if term not in effective_ignored),
        claim_terms=tuple(term for term in terms.claim_terms if term not in effective_ignored),
        location_terms=tuple(term for term in terms.location_terms if term not in effective_ignored),
        markers=terms.markers,
        subject_terms=tuple(term for term in terms.subject_terms if term not in effective_ignored),
        relation_terms=terms.relation_terms,
        disjunction_groups=tuple(
            tuple(t for t in grp if t not in effective_ignored)
            for grp in terms.disjunction_groups
            if any(t not in effective_ignored for t in grp)
        ),
    )


_WHO_IS_PERSON_Q_RE = re.compile(
    r"^(?:(?:و|ف)?(?:من|مين)\s+(?:هو|هي)\s+|who\s+(?:is|was)\s+)",
    re.IGNORECASE,
)


def _subject_tokens_in_proximity(
    subject_terms: Sequence[str],
    norm_text: str,
    *,
    max_span: int = 5,
) -> bool:
    """True when all multi-word person-name stems appear close together in substantive text.

    Avoids requiring a fixed dictionary of job titles for 'من هو <full name>' queries:
    any substantive news text mentioning all parts of a person's name within a tight
    window (e.g. 'الاسم المقصود', 'الدكتور الاسم المقصود') satisfies the person relation,
    while scattered coincidental occurrences of first/last names far apart do not.
    """
    if len(subject_terms) < 2 or not norm_text:
        return False
    tokens = [_strip_affixes(w) for w in _WORD_RE.findall(norm_text)]
    tokens = [t for t in tokens if t]
    if len(tokens) < 10:
        return False
    target_positions: list[list[int]] = []
    for term in subject_terms:
        positions = [
            idx for idx, tok in enumerate(tokens)
            if tok == term or _stem_match_suffix(tok) == term
        ]
        if not positions:
            return False
        target_positions.append(positions)
    # Check if there exists a tuple of positions (one per name token) within max_span.
    first_positions = target_positions[0]
    for p0 in first_positions:
        lo, hi = p0, p0
        ok = True
        for other_pos in target_positions[1:]:
            nearest = min(other_pos, key=lambda p: abs(p - p0))
            lo = min(lo, nearest)
            hi = max(hi, nearest)
            if (hi - lo) > max_span:
                ok = False
                break
        if ok:
            return True
    return False


def _person_is_identified(terms: QuestionTerms, norm_text: str, item: Mapping[str, Any]) -> bool:
    """True when the named person is presented as a subject, not a passing mention.

    A "من هو/هي <name>" question needs evidence that actually identifies the
    person. The name must either head its sentence (optionally after a role
    prefix such as الدكتور/الوزير), be followed within three tokens by a
    copula/verb predicate, appear in the newspaper headline as subject, or be
    discussed in at least two sentences with an identifying role cue nearby.
    A possessive mention inside someone else's sentence ("مساهمة الدكتور
    الاسم المقصود في نشر الثقافة...") fails all of these.
    """
    subject = tuple(terms.subject_terms)
    if len(subject) < 2 or not norm_text:
        return False
    verbs = {
        "هو", "هي", "يعد", "تعد", "يعتبر", "تعتبر", "يعمل", "تعمل", "قال", "قالت",
        "اعلن", "اعلنت", "يعلن", "تعلن", "اكد", "اكدت", "يؤكد", "صرح", "صرحت",
        "يشرح", "تشرح", "يؤكد", "تحدث", "تحدثت", "شارك", "شاركت", "فاز", "فازت",
        "حقق", "حققت", "اطلق", "اطلقت", "كشف", "كشفت", "اوضح", "اوضحت", "تولى",
        "تولت", "يشغل", "تشغل", "اشتهر", "اشتهرت", "يلقب", "تلقب", "يؤسس",
        "اسس", "أسس", "ينضم", "انضم", "انضمت", "يلعب", "يلعب", "يدرب",
        "تألق", "تألقت", "تتوسع", "توسع", "تحدث", "تحدثت", "يستمر", "تستمر",
    }
    role_cues = {
        "دكتور", "طبيب", "جراح", "عالم", "استاذ", "أستاذ", "كاتب", "مؤلف",
        "شاعر", "ناقد", "فنان", "ممثل", "ممثله", "مطرب", "مطربه", "لاعب",
        "مدرب", "وزير", "وزيره", "رئيس", "رئيسه", "محافظ", "نائب", "مهندس",
        "اعلامي", "صحفي", "مخرج", "ملحن", "مؤسس", "قائد", "ضابط", "شيخ",
        "سيدة", "سيده", "رجل", "مدير", "مستشار", "صانع", "باحث", "مفكر",
    }

    def _sentence_has_name(tokens: list[str]) -> bool:
        cleaned = [_strip_affixes(t) for t in tokens]
        positions: list[int] = []
        for term in subject:
            hits = [i for i, tok in enumerate(cleaned) if tok == term or _stem_match_suffix(tok) == term]
            if not hits:
                return False
            positions.append(hits[0])
        return (max(positions) - min(positions)) <= 5

    def _sentence_identifies(tokens: list[str]) -> bool:
        cleaned = [_strip_affixes(t) for t in tokens]
        positions: list[int] = []
        for term in subject:
            hits = [i for i, tok in enumerate(cleaned) if tok == term or _stem_match_suffix(tok) == term]
            if not hits:
                return False
            positions.append(hits[0])
        first, last = min(positions), max(positions)
        if (last - first) > 5:
            return False

        def _is_role_tok(tok: str) -> bool:
            return tok in role_cues or any(
                tok.startswith(cue) for cue in role_cues if len(cue) >= 4
            )

        descriptor_before = {
            "ذكرى", "ذكري", "احياء", "إحياء", "مؤلفات", "اعمال", "أعمال",
            "حول", "مؤسسه", "مؤسسة",
        }
        descriptor_after = {
            "موسوعته", "مؤلفاته", "اعماله", "أعماله", "حياته", "مسيرته", "ذكراه",
        }
        institution_before = {"مؤسسه", "مؤسسة", "مركز", "مستشفى", "مستشفي", "جمعيه", "جمعية", "معهد"}
        copula_after = {"هو", "هي", "يعد", "تعد", "يعتبر", "تعتبر", "مستمر", "مستمرة", "حاضر", "حاضرة"}
        # Name heads the sentence (role prefixes allowed before it).
        prefix = cleaned[:first]
        if len(prefix) <= 3 and all(tok in role_cues or tok in {"ال", "سيد", "السيد", "السيدة"} for tok in prefix):
            return True
        # Action verb immediately before the name in a reasonably focused
        # sentence ("حققت الاسم المقصود ميدالية...").
        preceding = cleaned[max(0, first - 2):first]
        if len(cleaned) <= 30 and any(tok in verbs for tok in preceding):
            return True
        # Copula / role / state predicate immediately after the name
        # ("الاسم المقصود مستمر...", "الاسم المقصود هو جراح القلب..."). A generic
        # action verb alone ("أسهم في الثقافة...") does not identify anyone.
        following = cleaned[last + 1:last + 5]
        if any(tok in copula_after or _is_role_tok(tok) for tok in following):
            return True
        if any(tok in descriptor_after for tok in following):
            return True
        # Role/descriptor/theme cue immediately before an early mention
        # ("العالم المصري الاسم المقصود", "إحياء ذكرى الاسم المقصود", "صانع المحتوى
        # الاسم المقصود"). A cue buried deep in a long sentence about another
        # subject ("...إلى مساهمة الدكتور الاسم المقصود في نشر...") is passing.
        if first <= 20 and any(
            _is_role_tok(tok) or tok in descriptor_before for tok in preceding
        ):
            return True
        # Institution named for the person ("مؤسسة الاسم المقصود للقلب...").
        if preceding and preceding[-1] in institution_before:
            return True
        return False

    segments = [str(item.get("title") or "")] if item.get("source_type") != "youtube" else []
    segments.append(norm_text)
    sent_token_lists: list[list[str]] = []
    seen_sentences: set[tuple[str, ...]] = set()
    for segment in segments:
        for sentence in re.split(r"[.!؟?\n]+", str(segment or "")):
            toks = _WORD_RE.findall(sentence)
            if not toks:
                continue
            key = tuple(_strip_affixes(t) for t in toks)
            if key in seen_sentences:
                continue
            seen_sentences.add(key)
            sent_token_lists.append(toks)
    # Drop near-duplicate sentences (title-prefixed copies of the same summary
    # sentence) so one passing mention cannot masquerade as multi-sentence
    # coverage merely because title, summary, and chunk repeat the same words.
    deduped: list[list[str]] = []
    deduped_token_sets: list[set[str]] = []
    for toks in sorted(sent_token_lists, key=len, reverse=True):
        tok_set = {_strip_affixes(t) for t in toks}
        if any(
            len(tok_set & kept) / max(1, max(len(tok_set), len(kept))) >= 0.8
            for kept in deduped_token_sets
        ):
            continue
        deduped.append(toks)
        deduped_token_sets.append(tok_set)
    sent_token_lists = deduped
    name_sentences = [toks for toks in sent_token_lists if _sentence_has_name(toks)]
    if any(_sentence_identifies(toks) for toks in name_sentences):
        return True
    if len(name_sentences) < 2:
        return False
    # Discussed in multiple sentences: require an identifying role cue in the
    # immediate neighbourhood of at least one full-name occurrence.
    for toks in name_sentences:
        cleaned = [_strip_affixes(t) for t in toks]
        positions = [
            i for i, tok in enumerate(cleaned)
            if tok in subject or _stem_match_suffix(tok) in subject
        ]
        for pos in positions:
            window = cleaned[max(0, pos - 4):pos + 6]
            if any(tok in role_cues for tok in window):
                return True
    return False


_RATE_TRIGGER_RE = re.compile(r"(?:^|\s)(?:نسبه|نسبة|معدل|معدلات)(?:$|\s|ه|ات)")
_RATE_FIGURE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:%|٪|بالمئه|بالمئة|في المئه|في المئة)"
    r"|([\u0660-\u0669]+(?:[.,]\u0660-\u0669+)?)\s*(?:%|٪)"
)
_POPULATION_QUALIFIERS = (
    "شباب", "نساء", "فتيات", "ذكور", "اناث", "إناث", "رجال", "اطفال", "أطفال",
    "شابات", "بنات", "خريجين",
)
_EGYPT_RATE_CUES = ("مصر", "المصريه", "المصري", "مصري")


def _rate_topic_stems(terms: QuestionTerms) -> tuple[str, ...]:
    rate_words = {"نسبه", "نسبة", "معدل", "معدلات", "عدد", "كم", "كام"}
    locations = set(terms.location_terms)
    return tuple(
        term for term in (*terms.subject_terms, *terms.entity_terms)
        if term not in rate_words and term not in locations
    )


def _rate_claim_supported(question_norm: str, terms: QuestionTerms, norm_text: str) -> bool:
    """True when an explicit percentage in the text supports the asked rate.

    The percentage must sit near the asked topic, must not be restricted to a
    population the question did not ask about, must not be attributed to a
    foreign country when the question is Egyptian (or country-unspecified on
    this Egyptian archive), and must not carry a different calendar year than
    the one asked about. Job-vacancy counts and bare numbers never qualify.
    """
    if not _RATE_TRIGGER_RE.search(question_norm or ""):
        return True
    topic_stems = _rate_topic_stems(terms)
    if not topic_stems or not norm_text:
        return False
    asked_years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question_norm or ""))
    asked_foreign = [c for c in _FOREIGN_EVENT_COUNTRY_TERMS if c in (question_norm or "")]
    asks_egypt = any(cue in (question_norm or "") for cue in _EGYPT_RATE_CUES)
    for match in _RATE_FIGURE_RE.finditer(norm_text):
        start, end = match.start(), match.end()
        # Scope the figure to its own sentence: a percentage about heat-exposed
        # workers in one sentence must not answer an unemployment question
        # merely because "بطالة" appears 150 characters later.
        sent_start = max(norm_text.rfind(sep, 0, start) for sep in ".!؟\n؛") + 1
        sent_end_candidates = [i for i in (norm_text.find(sep, end) for sep in ".!؟\n؛") if i != -1]
        sent_end = min(sent_end_candidates) if sent_end_candidates else len(norm_text)
        window = norm_text[sent_start:sent_end]
        if not any(_term_in_text(stem, window) for stem in topic_stems):
            continue
        # Population restriction the user did not ask for (e.g. youth-only
        # unemployment must not answer a generic national rate). A population
        # that is inherent to the asked topic's own definition (spinsterhood
        # is measured among women) does not count as a restriction.
        qualifiers = [q for q in _POPULATION_QUALIFIERS if q in window]
        inherent = {"عنوس"}
        topic_text = " ".join(topic_stems)
        if any(marker in topic_text for marker in inherent):
            qualifiers = [q for q in qualifiers if q not in {"نساء", "فتيات", "بنات", "شابات"}]
        if qualifiers and not any(q in (question_norm or "") for q in qualifiers):
            continue
        # Calendar-year mismatch inside the very sentence carrying the figure.
        years_in_window = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", window))
        if asked_years and years_in_window and not (years_in_window & asked_years):
            continue
        if asked_foreign:
            if not any(country in window for country in asked_foreign):
                continue
        elif asks_egypt:
            if any(c in window for c in _FOREIGN_EVENT_COUNTRY_TERMS) and not any(
                cue in window for cue in _EGYPT_RATE_CUES
            ):
                continue
        else:
            # Country-unspecified rate on an Egyptian archive: a figure the
            # source itself attributes to a foreign country is not an Egyptian
            # statistic, and an Egyptian-attributed or unattributed figure is.
            if any(c in window for c in _FOREIGN_EVENT_COUNTRY_TERMS) and not any(
                cue in window for cue in _EGYPT_RATE_CUES
            ):
                continue
        return True
    return False


_WEATHER_FORECAST_CUES = (
    "درجات الحراره", "درجه الحراره", "درجات", "مئويه", "°", "امطار", "أمطار",
    "رياح", "شبوره", "شبورة", "غيوم", "مشمس", "حار", "بارده", "بارد", "معتدل",
    "صقيع", "عواصف", "موجات حاره", "موجة حارة", "انخفاض الحراره", "ارتفاع الحراره",
    "انخفاض", "ارتفاع", "تقلبات", "حراره", "الحراره", "بروده", "سقوط امطار",
)


def _is_weather_forecast_question(question_norm: str) -> bool:
    if "طقس" not in (question_norm or ""):
        return False
    return any(
        cue in (question_norm or "")
        for cue in ("توقع", "توقعات", "حاله الطقس", "حالة الطقس", "طقس اليوم", "طقس الغد")
    ) or bool(re.search(r"(?:^|\s)(?:ما|كيف)\s+(?:هو\s+)?(?:حاله|حالة)?\s*الطقس", question_norm or ""))


def _weather_forecast_supported(norm_text: str) -> bool:
    """Metadata alone is never a forecast: require an actual condition/temperature."""
    if not norm_text or not any(cue in norm_text for cue in _WEATHER_FORECAST_CUES):
        return False
    return any(
        stem in norm_text
        for stem in ("طقس", "ارصاد", "أرصاد", "توقع", "حراره", "حرارة", "امطار", "أمطار", "رياح")
    )


def _weather_egypt_scope_supported(norm_text: str) -> bool:
    """True when a nationwide forecast is clearly scoped to Egypt.

    A domestic weather bulletin may name the Egyptian Meteorological Authority
    and Egyptian regions without repeating the word ``مصر``; the question's
    ``في مصر`` is a scope, not a literal-token requirement. A foreign forecast
    that names only its own regions is not accepted.
    """
    text = norm_text or ""
    if "مصر" in text:
        return True
    # "الهيئة العامة للأرصاد الجوية" normalizes to "الهيئه العامه للارصاد
    # الجويه", so match on the "ارصاد ... جويه" pair rather than a fixed prefix.
    authority = bool(re.search(r"(?:ارصاد|أرصاد)[^.]{0,20}(?:جويه|جوية)", text))
    region = any(
        cue in text
        for cue in (
            "القاهره والمحافظات", "السواحل الشماليه", "الوجه البحري",
            "الدلتا", "الصعيد", "سيناء",
        )
    )
    return authority and region


_CAIRO_TZ = ZoneInfo("Africa/Cairo")
_WEEKDAY_CUES = {
    0: ("monday", "الاثنين", "الإثنين"),
    1: ("tuesday", "الثلاثاء"),
    2: ("wednesday", "الأربعاء", "الاربعاء"),
    3: ("thursday", "الخميس"),
    4: ("friday", "الجمعة"),
    5: ("saturday", "السبت"),
    6: ("sunday", "الأحد", "الاحد"),
}


def _weather_forecast_date_matches(
    item: Mapping[str, Any], norm_text: str, *, today: date | None = None
) -> bool:
    """Reject an explicitly dated forecast that is not for today in Cairo.

    A previous-evening bulletin is valid when its weekday names today. If a
    weekday is present, infer the first occurrence after the publication date;
    this distinguishes yesterday's Thursday forecast from last week's one.
    Undated sources are accepted only when published today or yesterday.
    """
    current_day = today or datetime.now(_CAIRO_TZ).date()
    published_raw = str(item.get("published_at") or "")[:10]
    try:
        published_day = date.fromisoformat(published_raw)
    except ValueError:
        published_day = None
    if published_day is None:
        return False

    text = str(norm_text or "").lower()
    stated_weekdays = [
        weekday for weekday, forms in _WEEKDAY_CUES.items()
        if any(normalize_text(form).lower() in text for form in forms)
    ]
    if stated_weekdays:
        if published_day == current_day and current_day.weekday() in stated_weekdays:
            return True
        forecast_day = None
        for offset in range(1, 8):
            candidate = published_day.fromordinal(published_day.toordinal() + offset)
            if candidate.weekday() in stated_weekdays:
                forecast_day = candidate
                break
        return forecast_day == current_day
    return 0 <= (current_day - published_day).days <= 1


def _is_current_fuel_price_question(question_norm: str) -> bool:
    asks_prices = any(term in question_norm for term in ("اسعار", "أسعار", "سعر"))
    asks_fuel = any(term in question_norm for term in ("بنزين", "السولار", "سولار", "الوقود", "وقود"))
    asks_current = any(term in question_norm for term in ("حاليا", "الان", "اليوم", "دلوقتي", "الآن"))
    return asks_prices and asks_fuel and asks_current


def _fuel_price_supported(
    item: Mapping[str, Any], norm_text: str, *, today: date, question_norm: str = ""
) -> bool:
    """Require actual pump-price evidence for current gasoline/diesel queries."""
    needs_gasoline = "بنزين" in question_norm
    needs_diesel = any(term in question_norm for term in ("سولار", "ديزل"))
    fuel_type = (
        (not needs_gasoline or "بنزين" in norm_text)
        and (not needs_diesel or any(term in norm_text for term in ("سولار", "ديزل")))
    )
    pump_unit = any(term in norm_text for term in ("للتر", "لتر", "جنيه للتر", "egp/l", "جنيه"))
    numeric_price = bool(re.search(r"(?<!\w)(?:\d{1,3}(?:[,،.]\d{3})+|\d{2,5})(?:\.\d+)?(?!\w)", norm_text))
    current_or_effective_cue = any(
        cue in norm_text
        for cue in (
            "السعر الحالي", "الاسعار الحالية", "الأسعار الحالية", "اليوم", "حاليا",
            "اعتبارا من", "اعتبارًا من", "بدء تطبيق", "بدأ تطبيق", "سعر البيع الرسمي",
        )
    )
    if not (fuel_type and pump_unit and numeric_price and current_or_effective_cue):
        return False
    try:
        published = date.fromisoformat(str(item.get("published_at") or "")[:10])
    except ValueError:
        return False
    age_days = (today - published).days
    return 0 <= age_days <= 1


def _is_incidental_landmark_subject(terms: QuestionTerms, norm_text: str, item: Mapping[str, Any]) -> bool:
    """True when every subject occurrence is only a landmark reference.

    "ازدحام أمام محطة مترو الأنفاق" mentions the metro as a place landmark in a
    traffic story; it does not report on the metro system. A subject that
    appears in the headline, or anywhere as a grammatical subject, is not
    incidental under this rule.
    """
    subject = tuple(
        term for term in terms.subject_terms if term not in terms.location_terms
    )
    if not subject or not norm_text:
        return False
    if item.get("source_type") != "youtube":
        title_norm = normalize_text(str(item.get("title") or ""))
        if any(_term_in_text(term, title_norm) for term in subject):
            return False
    landmark_cues = {"بجوار", "امام", "أمام", "عند", "قرب", "بالقرب", "محيط", "بمحيط", "محطه", "محطة", "ميدان"}
    landmark_stems = {cue.rstrip("ه") for cue in landmark_cues} | landmark_cues
    saw_occurrence = False
    for term in subject:
        for match in _occurrence_pattern(term).finditer(norm_text):
            saw_occurrence = True
            left = norm_text[max(0, match.start() - 90):match.start()]
            prefix_tokens = [_strip_affixes(tok) for tok in _WORD_RE.findall(left)][-3:]
            def _is_landmark_tok(tok: str) -> bool:
                plural_stem = tok[:-2] if len(tok) > 4 and tok.endswith("ات") else tok
                return (
                    tok in landmark_cues
                    or _stem_match_suffix(tok) in landmark_stems
                    or plural_stem.rstrip("ه") in landmark_stems
                )
            if not any(_is_landmark_tok(tok) for tok in prefix_tokens):
                return False
    return saw_occurrence


_HISTORICAL_QUESTION_CUES = (
    "تاريخ", "تاريخي", "تاريخيه", "ثوره", "عرابي", "1881", "1882",
    "1919", "1952", "1973", "25 يناير", "30 يونيو", "قديما", "القرن",
    "عهد", "ملكي", "الاحتلال البريطاني", "محمد علي", "الخديوي",
)
_HISTORICAL_ITEM_CUES = (
    "الثوره العرابيه", "احمد عرابي", "عرابي", "الخديوي توفيق", "الاحتلال البريطاني",
    "الصف الثالث الثانوي", "الصف الاول الثانوي", "منهج التاريخ", "ماده التاريخ",
    "درس تاريخ", "شرح تاريخ", "1881", "1882", "ثوره 1919", "ثوره يوليو",
    "القرن التاسع عشر", "القرن الثامن عشر", "عهد محمد علي", "عهد اسماعيل",
)
_ECONOMY_MACRO_CUES = (
    "تضخم", "سعر الصرف", "الدولار", "البنك المركزي", "الموازنه", "النمو الاقتصادي",
    "الناتج المحلي", "صندوق النقد", "الديون الخارجيه", "الاستثمار الاجنبي",
    "البطاله", "الحكومه", "مجلس الوزراء", "وزاره الماليه", "وزاره التخطيط",
    "الاسعار", "التموين", "الصادرات", "الواردات", "الاحتياطي النقدي",
    "سعر الفائده", "السوق المصري", "البورصه المصريه", "قناه السويس", "السياحه",
    "الاقتصاد المصري", "الوضع الاقتصادي", "السياسه النقديه",
)
_ECONOMY_MICRO_COMPANY_CUES = (
    "مصنع بوليستر", "شركه ", "تخفيض ديون شركه", "ارباح شركه", "مساهمي شركه",
    "افتتاح مصنع", "مشروع مصنع", "شركات قطاع خاص", "جمعيه عموميه لشركه",
)


def _is_historical_mismatch(item: Mapping[str, Any], question_norm: str) -> bool:
    """Reject historical/curriculum items when the user asks a contemporary question."""
    if any(_normalize_arabic_for_match(cue) in question_norm for cue in _HISTORICAL_QUESTION_CUES):
        return False
    title_norm = normalize_text(str(item.get("title") or ""))
    text_norm = normalize_text(_item_text(item))
    combined = f"{title_norm} {text_norm}"
    return any(_normalize_arabic_for_match(cue) in combined for cue in _HISTORICAL_ITEM_CUES)


def _is_micro_company_for_macro_question(item: Mapping[str, Any], question_norm: str) -> bool:
    """Reject isolated company/factory stories for broad national economy questions."""
    is_macro_econ = any(
        cue in question_norm
        for cue in ("وضع مصر الاقتصادي", "الوضع الاقتصادي", "الاقتصاد المصري", "احوال اقتصاديه", "حاله الاقتصاد")
    )
    if not is_macro_econ:
        return False
    title_norm = normalize_text(str(item.get("title") or ""))
    text_norm = normalize_text(_item_text(item))
    combined = f"{title_norm} {text_norm}"
    has_micro = any(_normalize_arabic_for_match(cue) in combined for cue in _ECONOMY_MICRO_COMPANY_CUES)
    if not has_micro:
        return False
    has_macro = any(_normalize_arabic_for_match(cue) in combined for cue in _ECONOMY_MACRO_CUES)
    return not has_macro


def assess_evidence(
    question: str,
    retrieved: Iterable[Mapping[str, Any]],
    *,
    extra_terms: Iterable[str] = (),
    ignored_terms: Iterable[str] = (),
    min_entity_coverage: float = 0.5,
    min_claim_coverage: float = 0.5,
    min_overall: float = 0.5,
    min_subject_coverage: float | None = None,
    now: datetime | None = None,
) -> EvidenceAssessment:
    """Assess whether retrieved items cover the question's subject and relation.

    ``usable_items`` preserves retrieval order. Items that only match a generic
    stem are excluded, which prevents unrelated stories from being cited. When
    the question names an institution, that institution must appear in the
    evidence; a related story about the same topic is not enough.

    Two-subject questions require both subjects. Questions with three or more
    subjects require at least 75% coverage. Requested-information relations
    such as ``مواعيد``, ``أسباب``, or ``نتيجة`` must have a real answer cue in
    the same item; a shared topic keyword is not enough.
    """
    question = detect_and_convert_english_keyboard_arabic(question or "")
    items = _group_related_chunks([dict(item) for item in retrieved])
    terms = _apply_ignored_terms(
        extract_question_terms(question, extra_terms=extra_terms),
        ignored_terms,
    )

    required_institutions = _required_institution_terms(question, terms)
    hard_relations = tuple(
        relation for relation in terms.relation_terms
        if relation in _HARD_RELATION_TERMS
    )
    if min_subject_coverage is None:
        subject_threshold = 1.0 if len(terms.subject_terms) <= 2 else 0.75
    else:
        subject_threshold = float(min_subject_coverage)

    if terms.markers:
        matching = [
            item for item in items
            if all(marker_matches_text(marker, normalize_text(_item_text(item))) for marker in terms.markers)
        ]
        return EvidenceAssessment(
            sufficient=bool(matching),
            reason="explicit_marker" if matching else "missing_marker",
            confidence=1.0 if matching else 0.0,
            usable_items=matching,
            matched_terms=list(terms.markers),
            terms=terms,
        )

    if not items:
        return EvidenceAssessment(
            sufficient=False,
            reason="no_results",
            confidence=0.0,
            terms=terms,
        )

    question_norm = normalize_text(question)
    # Filter historical educational/past-event noise and isolated micro-company
    # noise on contemporary/macro questions before generic or specific checks.
    filtered_items: list[dict[str, Any]] = []
    historical_rejected = 0
    micro_rejected = 0
    for item in items:
        if _is_historical_mismatch(item, question_norm):
            historical_rejected += 1
            continue
        if _is_micro_company_for_macro_question(item, question_norm):
            micro_rejected += 1
            continue
        filtered_items.append(item)
    items = filtered_items
    if not items:
        reason = (
            "historical_mismatch"
            if historical_rejected
            else ("micro_company_mismatch" if micro_rejected else "no_results")
        )
        return EvidenceAssessment(
            sufficient=False,
            reason=reason,
            confidence=0.0,
            terms=terms,
        )

    if not terms.has_specific_terms:
        return EvidenceAssessment(
            sufficient=bool(items),
            reason="general_query" if items else "no_results",
            confidence=1.0 if items else 0.0,
            usable_items=items,
            terms=terms,
        )

    from src.arabic_query import is_broad_domain_request as _is_broad_domain_req
    if _is_broad_domain_req(question):
        return EvidenceAssessment(
            sufficient=bool(items),
            reason="sufficient" if items else "no_results",
            confidence=1.0 if items else 0.0,
            usable_items=items,
            terms=terms,
        )
    ahly_club_question = _question_is_about_ahly_club(question)
    details_requested = bool(_DETAIL_REQUEST_RE.search(question_norm))
    incident_claim_requested = any(
        _is_incident_claim(claim) for claim in terms.claim_terms
    )
    is_who_is_named_person = bool(
        _WHO_IS_PERSON_Q_RE.search(question_norm)
        and len(terms.subject_terms) >= 2
        and not terms.claim_terms
        and not terms.location_terms
    )
    is_multi_location_comparison = bool(
        len(terms.location_terms) >= 2
        and re.search(r"(?:^|\s)(?:قارن|مقارنه|الفرق\s+بين|ايهما)(?:$|\s)", question_norm)
    )
    is_weather_forecast = _is_weather_forecast_question(question_norm)
    if now is None:
        current_day = datetime.now(_CAIRO_TZ).date()
    elif now.tzinfo is None:
        current_day = now.replace(tzinfo=_CAIRO_TZ).date()
    else:
        current_day = now.astimezone(_CAIRO_TZ).date()
    is_current_fuel_price = _is_current_fuel_price_question(question_norm)
    is_rate_question = bool(_RATE_TRIGGER_RE.search(question_norm))
    usable: list[dict[str, Any]] = []
    best = Coverage()
    usable_best = Coverage()
    quality_rejected = 0
    temporal_rejected = 0
    proximity_rejected = 0
    passing_mention_rejected = 0
    absence_rejected = 0
    detail_rejected = 0
    transfer_rejected = 0
    foreign_event_rejected = 0
    rate_rejected = 0
    weather_rejected = 0
    fuel_price_rejected = 0
    off_topic_personal_rejected = 0
    incidental_landmark_rejected = 0
    for item in items:
        if not _item_passes_quality_check(item, question=question):
            quality_rejected += 1
            continue
        if is_who_is_named_person and item.get("source_type") == "youtube":
            # Transcript text is the only positive evidence, but a clearly
            # unrelated personal/litigation headline can veto the candidate.
            # This prevents an incidental name mention in a divorce/court video
            # from becoming a biography when the user only asked who someone is.
            video_title = normalize_text(str(item.get("title") or ""))
            personal_story_cues = (
                "طلاق", "زوجة", "زوجته", "محامي", "قضية", "محكمة",
                "divorce", "wife", "lawyer", "court",
            )
            if any(cue in video_title for cue in personal_story_cues) and not any(
                cue in question_norm for cue in personal_story_cues
            ):
                off_topic_personal_rejected += 1
                continue
        if not _item_matches_explicit_year(item, question):
            temporal_rejected += 1
            continue
        raw_text = _item_text(item)
        if is_current_fuel_price and not _fuel_price_supported(
            item, normalize_text(raw_text), today=current_day,
            question_norm=question_norm,
        ):
            fuel_price_rejected += 1
            continue
        if ahly_club_question:
            # A USD/bank bulletin that mentions "البنك الأهلي المصري" is not
            # evidence about the football club.
            raw_text = _strip_nonclub_ahly_references(raw_text)
        norm_item = normalize_text(raw_text)
        coverage = term_coverage(raw_text, terms)
        if coverage.overall > best.overall:
            best = coverage
        effective_subj_threshold = (
            0.5 if (is_multi_location_comparison or is_weather_forecast) else subject_threshold
        )
        if terms.subject_terms:
            entity_ok = coverage.subject_coverage >= effective_subj_threshold
        else:
            entity_ok = (
                coverage.entity_coverage >= min_entity_coverage
                if terms.entity_terms else True
            )
        claim_ok = (
            coverage.claim_coverage >= min_claim_coverage
            if terms.claim_terms else True
        )
        if is_who_is_named_person:
            # For "من هو/هي <full name>" queries, require the person's name tokens
            # to appear together in proximity AND presented as the sentence
            # subject (or headline subject). A mere possessive/passing mention
            # inside another person's story does not identify anyone.
            relation_ok = (
                _subject_tokens_in_proximity(terms.subject_terms, norm_item)
                and _person_is_identified(terms, norm_item, item)
                and all(
                    relation_matches_text(relation, norm_item)
                    for relation in hard_relations
                    if relation != "شخص"
                )
            )
        else:
            relation_ok = all(
                relation_matches_text(relation, norm_item)
                for relation in hard_relations
            )
        institution_ok = all(
            _term_in_text(term, norm_item) for term in required_institutions
        )
        if is_multi_location_comparison:
            location_ok = any(
                _location_term_in_text(term, norm_item, question_norm)
                for term in terms.location_terms
            )
        else:
            location_ok = all(
                _location_term_in_text(term, norm_item, question_norm)
                for term in terms.location_terms
            )
            if (
                not location_ok
                and is_weather_forecast
                and {normalize_text(term) for term in terms.location_terms} == {"مصر"}
                and _weather_egypt_scope_supported(norm_item)
            ):
                location_ok = True
        if (
            entity_ok
            and claim_ok
            and relation_ok
            and institution_ok
            and location_ok
            and coverage.overall >= min_overall
        ):
            if _is_absence_only_mention(terms, norm_item):
                absence_rejected += 1
                continue
            if _youtube_foreign_event_title_mismatch(item, terms):
                foreign_event_rejected += 1
                continue
            if (
                details_requested
                and incident_claim_requested
                and not hard_relations
                and not _has_substantive_incident_report(norm_item)
            ):
                detail_rejected += 1
                continue
            if not _transfer_claim_bound_to_subject(question, terms, norm_item):
                transfer_rejected += 1
                continue
            if _is_passing_incidental_mention(terms, norm_item, item=item):
                passing_mention_rejected += 1
                continue
            if _is_incidental_landmark_subject(terms, norm_item, item):
                incidental_landmark_rejected += 1
                continue
            if is_rate_question and not _rate_claim_supported(question_norm, terms, norm_item):
                rate_rejected += 1
                continue
            if is_weather_forecast:
                if (
                    not _weather_forecast_supported(norm_item)
                    or not _weather_forecast_date_matches(item, norm_item, today=current_day)
                ):
                    weather_rejected += 1
                    continue
            if not _youtube_collective_window_coherent(item, terms, hard_relations, question_norm):
                proximity_rejected += 1
                continue
            usable.append(item)
            if coverage.overall > usable_best.overall:
                usable_best = coverage

    if usable:
        return EvidenceAssessment(
            sufficient=True,
            reason="sufficient",
            confidence=usable_best.overall,
            usable_items=usable,
            matched_terms=list(usable_best.matched_terms),
            terms=terms,
            best_coverage=usable_best,
        )

    if quality_rejected == len(items):
        reason = "low_quality_transcript"
    elif absence_rejected and not usable:
        reason = "absence_only_mention"
    elif detail_rejected and not usable:
        reason = "insufficient_incident_reporting"
    elif transfer_rejected and not usable:
        reason = "transfer_claim_subject_mismatch"
    elif passing_mention_rejected and not usable:
        reason = "passing_incidental_mention"
    elif off_topic_personal_rejected and not usable:
        reason = "off_topic_personal_transcript"
    elif incidental_landmark_rejected and not usable:
        reason = "incidental_landmark_mention"
    elif rate_rejected and not usable:
        reason = "insufficient_rate_evidence"
    elif weather_rejected and not usable:
        reason = "insufficient_weather_evidence"
    elif fuel_price_rejected and not usable:
        reason = "insufficient_fuel_price_evidence"
    elif foreign_event_rejected and not usable:
        reason = "foreign_event_title_mismatch"
    elif temporal_rejected and (temporal_rejected + quality_rejected) == len(items):
        reason = "temporal_mismatch"
    elif proximity_rejected and not usable:
        reason = "disjoint_transcript_segments"
    elif required_institutions and not any(
        all(_term_in_text(term, normalize_text(_item_text(item))) for term in required_institutions)
        for item in items
    ):
        reason = "insufficient_institution_coverage"
    elif hard_relations and not any(
        all(
            relation_matches_text(relation, normalize_text(_item_text(item)))
            for relation in hard_relations
        )
        for item in items
    ):
        reason = "insufficient_relation_coverage"
    elif terms.subject_terms and best.subject_coverage < subject_threshold:
        reason = "insufficient_subject_coverage"
    elif terms.location_terms and not any(
        all(
            _location_term_in_text(
                term, normalize_text(_item_text(item)), question_norm
            )
            for term in terms.location_terms
        )
        for item in items
    ):
        reason = "insufficient_location_coverage"
    elif terms.entity_terms and best.entity_coverage < min_entity_coverage:
        reason = "insufficient_entity_coverage"
    elif terms.claim_terms and best.claim_coverage < min_claim_coverage:
        reason = "insufficient_claim_coverage"
    else:
        reason = "insufficient_coverage"
    return EvidenceAssessment(
        sufficient=False,
        reason=reason,
        confidence=best.overall,
        terms=terms,
        best_coverage=best,
        matched_terms=list(best.matched_terms),
    )


__all__ = [
    "Coverage",
    "EvidenceAssessment",
    "QuestionTerms",
    "assess_evidence",
    "extract_question_terms",
    "marker_matches_text",
    "normalize_text",
    "stem_token",
    "term_coverage",
]
