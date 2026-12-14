"""Deterministic Arabic query understanding shared by the router and RAG engine.

The module is intentionally lightweight and side-effect free. It normalizes
Arabic text, recognizes broad latest-news requests, rejects incomplete input,
and tags requested-information relations such as ``مواعيد`` or ``أسباب``. It
does not call an LLM, the YouTube Data API, or any other network service.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from src.date_window import is_historical_event_reference

_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_EXTENDED_ARABIC_INDIC = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
# Arabic question marks, commas, and semicolons are not ``\w``; this also
# removes Latin punctuation while keeping Arabic/Latin letters and digits.
_PUNCTUATION_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:[-_][A-Za-z0-9]+)*|[\u0600-\u06FF]+|\d+")


_QWERTY_TO_ARABIC = str.maketrans({
    "q": "ض", "w": "ص", "e": "ث", "r": "ق", "t": "ف", "y": "غ", "u": "ع",
    "i": "ه", "o": "خ", "p": "ح", "[": "ج", "]": "د",
    "a": "ش", "s": "س", "d": "ي", "f": "ب", "g": "ل", "h": "ا", "j": "ت",
    "k": "ن", "l": "م", ";": "ك", "'": "ط",
    "z": "ئ", "x": "ء", "c": "ؤ", "v": "ر", "n": "ى", "m": "ة",
    ",": "و", ".": "ز", "/": "ظ", "`": "ذ",
    "Q": "ض", "W": "ص", "E": "ث", "R": "ق", "T": "لإ", "Y": "إ", "U": "ع",
    "I": "ه", "O": "خ", "P": "ح", "A": "ش", "S": "س", "D": "ي", "F": "ب",
    "G": "لأ", "H": "أ", "J": "ت", "K": "ن", "L": "م", "Z": "ئ", "X": "ء",
    "C": "ؤ", "V": "ر", "N": "آ", "M": "ة",
})
_ENGLISH_COMMON_WORDS = frozenset({
    "news", "egypt", "cairo", "gaza", "youtube", "weather", "sports", "gold",
    "price", "prices", "today", "yesterday", "latest", "update", "updates", "what",
    "when", "where", "who", "why", "how", "the", "and", "or", "for", "with", "from",
    "about", "in", "on", "of", "to", "is", "are", "was", "were", "president",
    "economy", "politics", "rain", "fire", "fires", "accident", "accidents",
    "match", "football", "result", "results", "cause", "causes", "alexandria",
    "giza", "warraq", "assiut", "aswan", "dollar", "pound", "currency", "exchange",
    "rate", "rates", "bank", "market", "minister", "cabinet", "government",
    "egyptian", "health", "hospital", "hospitals", "social", "education",
    "school", "schools", "pension", "pensions", "inflation", "video", "videos",
    "channel", "channels", "report", "reports", "recent", "last", "days", "week",
    "month", "tell", "me", "show", "summarize", "summary", "any", "there",
    "has", "have", "been", "happened", "happening", "ceasefire", "parliament",
})
_QWERTY_ARABIC_CUES = frozenset({
    "اخبار", "خبر", "مصر", "قاهره", "جيزه", "اسكندريه", "غزه", "سعر", "اسعار",
    "ذهب", "دهب", "دولار", "طقس", "امطار", "حريق", "مباراه", "رياضه", "اقتصاد",
    "سياسه", "مجتمع", "تعليم", "صحه", "حوادث", "رئيس", "وزير", "حكومه", "ثوره",
    "اليوم", "نهارده", "امبارح", "امس", "اخر", "احدث", "اهم", "ملخص", "جديد",
    "ما", "ماذا", "ايه", "هل", "كم", "كيف", "متي", "اين", "فين", "مين", "ليه",
    "من", "في", "عن", "علي", "الي", "هو", "هي", "محافظه", "فلسطين", "سودان",
    "اهلي", "زمالك", "بترول", "بنزين", "كهرباء", "مياه", "وراق", "عطارين",
})
_ELONGATION_RE = re.compile(r"([\u0621-\u064A])\1{2,}")
_PHRASE_FILLERS_RE = re.compile(r"\b(?:من\s+فضلك|لو\s+سمحت|بعد\s+اذنك)\b")

NON_EGYPTIAN_COUNTRIES: frozenset[str] = frozenset({
    "فلسطين", "غزه", "السودان", "سودان", "ليبيا", "لبنان", "سوريا", "العراق",
    "عراق", "اليمن", "يمن", "الاردن", "اردن", "السعوديه", "سعوديه", "الامارات",
    "امارات", "قطر", "الكويت", "كويت", "البحرين", "بحرين", "عمان", "المغرب",
    "مغرب", "الجزائر", "جزائر", "تونس", "موريتانيا", "الصومال", "صومال",
    "اسرائيل", "ايران", "تركيا", "امريكا", "الولايات المتحده", "روسيا",
    "الصين", "صين", "فرنسا", "بريطانيا", "المانيا", "ايطاليا", "اسبانيا",
    "اوكرانيا", "اثيوبيا", "النيجر", "نيجر", "الهند", "هند", "اليابان", "يابان",
})


def _map_qwerty_to_arabic(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch == "b":
            out.append("لا")
        elif ch == "B":
            out.append("لآ")
        else:
            out.append(ch.translate(_QWERTY_TO_ARABIC))
    return "".join(out)


def detect_and_convert_english_keyboard_arabic(text: str) -> str:
    """Convert Arabic text accidentally typed on an English QWERTY keyboard.

    Conservative: never alters genuine Arabic text, real English questions,
    acronyms (IMF/GDP/BBC), or video/document IDs containing digits.
    """
    raw = str(text or "").strip()
    if not raw or re.search(r"[\u0600-\u06FF]", raw):
        return raw
    if not re.search(r"[A-Za-z]", raw):
        return raw
    # Do not touch explicit codes/IDs mixing letters and digits or all-caps acronyms.
    if re.search(r"(?:[A-Za-z]\d|\d[A-Za-z])", raw):
        return raw
    if re.fullmatch(r"[A-Z0-9_\-\s]+", raw):
        return raw
    # Preserve genuine English queries.
    latin_words = re.findall(r"[A-Za-z]+", raw.lower())
    if latin_words and sum(1 for w in latin_words if w in _ENGLISH_COMMON_WORDS) / len(latin_words) >= 0.4:
        return raw
    # Must contain only QWERTY-Arabic-compatible characters and whitespace/digits/question marks.
    if not re.fullmatch(r"[A-Za-z0-9\s,;'\[\]\./`?؟!]+", raw):
        return raw
    converted = _map_qwerty_to_arabic(raw)
    folded = (
        converted.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ء", "")
    )
    arabic_tokens = re.findall(r"[\u0600-\u06FF]+", folded)
    if not arabic_tokens:
        return raw
    stripped = [re.sub(r"^(?:[وفبك])?(?:ال|لل)", "", t) for t in arabic_tokens]
    cue_hits = sum(1 for tok, base in zip(arabic_tokens, stripped) if tok in _QWERTY_ARABIC_CUES or base in _QWERTY_ARABIC_CUES)
    al_hits = sum(1 for tok in arabic_tokens if tok.startswith("ال") and len(tok) >= 4)
    if cue_hits >= 1 or (len(arabic_tokens) >= 2 and al_hits >= 1):
        return converted
    return raw


def normalize_query_text(text: str) -> str:
    """Normalize Arabic and Latin text for deterministic matching.

    Converts Arabic text typed on an English QWERTY keyboard, collapses
    repeated character elongations, and folds hamza/alef variants, taa
    marbuta, alef maqsura, diacritics, tatweel, Arabic-Indic digits, and
    punctuation.
    """
    converted = detect_and_convert_english_keyboard_arabic(str(text or ""))
    value = unicodedata.normalize("NFKC", converted)
    value = value.translate(_ARABIC_INDIC).translate(_EXTENDED_ARABIC_INDIC)
    value = _DIACRITICS_RE.sub("", value)
    value = (
        value.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ء", "")
        .replace("\u0640", "")
    )
    value = _ELONGATION_RE.sub(r"\1", value)
    # A common informal price query starts with a doubled alef in ``اسعار``;
    # the general elongation rule intentionally only collapses 3+ letters so
    # ordinary doubled letters are preserved.
    value = re.sub(r"ا{2,}(?=سعار)", "ا", value)
    # Egyptian users commonly type colloquial/phonetic ``الدهب`` for gold.
    # Correct it only in a gold-price context so the place name Dahab is not
    # silently rewritten in geographic questions.
    tokens = value.split()
    gold_price_cues = {"سعر", "اسعار", "بكام", "عيار", "جرام", "جرامات", "اوقيه", "النهارده", "اليوم"}
    if "الدهب" in tokens and gold_price_cues.intersection(tokens):
        tokens = ["الذهب" if token == "الدهب" else token for token in tokens]
        value = " ".join(tokens)
    value = _PUNCTUATION_RE.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip().lower()


def tokenize_query(text: str) -> list[str]:
    """Split normalized text into Arabic/Latin words and numeric tokens."""
    return _TOKEN_RE.findall(normalize_query_text(text))


_MORPHOLOGICAL_GROUPS: tuple[tuple[str, ...], ...] = (
    ("حريق", "حرائق"),
    ("حادث", "حادثه", "حوادث"),
    ("سعر", "اسعار"),
    ("ذهب", "دهب"),
    ("مطر", "امطار"),
    ("سيل", "سيول"),
    ("جريمه", "جرائم"),
    ("ضحيه", "ضحايا"),
    ("قضيه", "قضايا"),
    ("شارع", "شوارع"),
    ("مصنع", "مصانع"),
    ("مدرسه", "مدارس"),
    ("منطقه", "مناطق"),
    ("مستشفي", "مستشفيات"),
    ("جامعه", "جامعات"),
    ("وزاره", "وزارات"),
    ("محافظه", "محافظات"),
    ("قطار", "قطارات"),
    ("مباراه", "مباريات"),
    ("وفاه", "وفيات"),
    ("اصابه", "اصابات"),
    ("فيضان", "فيضانات"),
    ("زلزال", "زلازل"),
    ("طريق", "طرق"),
    ("مدينه", "مدن"),
    ("قريه", "قري"),
    ("سوق", "اسواق"),
    ("مصرف", "مصارف"),
    ("بنك", "بنوك"),
    ("اجر", "اجور"),
    ("معاش", "معاشات"),
    ("عقوبه", "عقوبات"),
    ("هجوم", "هجمه", "هجمات"),
    ("غاره", "غارات"),
    ("اشتباك", "اشتباكات"),
    ("انتخاب", "انتخابات"),
    ("ازمه", "ازمات"),
    ("حدث", "احداث"),
    ("سبب", "اسباب"),
    ("هدف", "اهداف"),
    ("نتيجه", "نتائج"),
    ("خساره", "خسائر"),
    ("ربح", "ارباح"),
    ("سهم", "اسهم"),
    ("قانون", "قوانين"),
    ("مشروع", "مشاريع", "مشروعات"),
    ("انفجار", "انفجارات"),
    ("اعتقال", "اعتقالات"),
    ("مظاهره", "مظاهرات"),
    ("احتجاج", "احتجاجات"),
    ("تصريح", "تصريحات"),
    ("تطور", "تطورات"),
    ("دواء", "ادويه"),
    ("طبيب", "اطباء"),
    ("مواطن", "مواطنين", "مواطنون"),
    ("اسره", "اسر"),
    ("طفل", "اطفال"),
    ("عامل", "عمال", "عمالة", "عماله"),
    ("سياره", "عربيه", "سيارات", "عربيات"),
    ("مياه", "ميه"),
    ("كهرباء", "نور"),
    ("اموال", "فلوس", "جنيه"),
    ("قصف", "غاره", "غارات"),
    ("انهيار", "انهيارات"),
    ("تصادم", "تصادمات"),
)

def _fold_morph_key(token: str) -> str:
    value = str(token or "").strip()
    value = _DIACRITICS_RE.sub("", value)
    value = (
        value.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ء", "")
        .replace("\u0640", "")
    )
    return value.strip().lower()


_MORPHOLOGICAL_INDEX: dict[str, tuple[str, ...]] = {}
for _group in _MORPHOLOGICAL_GROUPS:
    _all_forms: list[str] = []
    for _w in _group:
        _raw_w = str(_w or "").strip().lower()
        _folded_w = _fold_morph_key(_w)
        if _raw_w and _raw_w not in _all_forms:
            _all_forms.append(_raw_w)
        if _folded_w and _folded_w not in _all_forms:
            _all_forms.append(_folded_w)
    for _item in _all_forms:
        _existing = _MORPHOLOGICAL_INDEX.get(_item, ())
        _MORPHOLOGICAL_INDEX[_item] = tuple(
            dict.fromkeys((*_existing, *(w for w in _all_forms if w != _item)))
        )


def arabic_morphological_variants(term: str) -> tuple[str, ...]:
    """Return normalized Arabic morphological equivalents (broken plurals, singulars, sound plurals).

    Shared across SQL candidate expansion, lexical scoring, and evidence assessment
    so plural/singular queries (e.g. حرائق↔حريق, حوادث↔حادث, مستشفيات↔مستشفي)
    align cleanly without weakening location or entity validation.
    """
    norm = normalize_query_text(term)
    if not norm:
        return ()
    core = re.sub(r"^(?:[وفبك])?(?:ال|لل)", "", norm).strip() or norm
    variants: list[str] = []

    def _add(val: str) -> None:
        v = val.strip()
        if v and v != core and v not in variants:
            variants.append(v)

    for eq in _MORPHOLOGICAL_INDEX.get(core, ()):
        _add(eq)

    # Algorithmic sound plural / dual reductions (conservative lengths).
    if len(core) > 5 and core.endswith("ات"):
        base = core[:-2]
        _add(base)
        _add(base + "ه")
        for eq in _MORPHOLOGICAL_INDEX.get(base, ()):
            _add(eq)
        for eq in _MORPHOLOGICAL_INDEX.get(base + "ه", ()):
            _add(eq)
    elif len(core) > 4 and core.endswith(("ين", "ون", "ان")):
        base = core[:-2]
        _add(base)
        for eq in _MORPHOLOGICAL_INDEX.get(base, ()):
            _add(eq)
    elif len(core) >= 4 and core.endswith("ه"):
        _add(core[:-1] + "ات")

    return tuple(variants)


def base_token(token: str) -> str:
    """Return a token without a leading conjunction and definite article."""
    value = normalize_query_text(token)
    return re.sub(r"^(?:[وفبك])?(?:ال|لل)", "", value).strip()


# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

# Base forms of news nouns. ``base_token`` removes the definite article.
NEWS_NOUN_BASES = {
    "اخبار", "خبر", "مستجد", "مستجدات", "تطور", "تطورات",
    "حدث", "احداث", "جديد", "جديده",
}

# Base forms that mark recency or a request for a summary (stripped of leading ``ال``).
LATEST_BASES = {
    "اخر", "احدث", "اهم", "ابرز", "ملخص", "خلاصه", "موجز",
    "مستجد", "مستجدات", "تطور", "تطورات", "جديد", "جديده",
    "ان", "الان", "حاليا", "يوم", "اليوم", "نهارده", "النهارده", "عاجل", "عاجله",
}

QUESTION_BASES = {
    "ما", "ماذا", "هل", "كيف", "ازاي", "متي", "امتي", "ليه", "لماذا",
    "اين", "فين", "من", "مين", "كم", "كام", "ايه", "اي",
}

REQUEST_BASES = {
    "محتاج", "عايز", "عاوز", "عاوزه", "عايزه", "اريد", "اعطني", "اعرض",
    "هات", "قولي", "اخبرني", "قدم", "لخص", "اذكر", "ارغب", "ابغي",
}

BROAD_SCOPE_BASES = {
    "مصر", "مصريه", "مصري", "محافظات", "وطن", "دوله",
    "عالم", "اقليم", "منطقه", "راهنه", "محليه", "محلي",
}

DATE_BASES = {
    "يوم", "اليوم", "نهارده", "النهارده", "امس", "امبارح", "انبارح", "نبارح", "بارح",
    "غدا", "بكره", "بكرا", "ان", "الان", "حاليا", "ماضي", "ماضيه", "سابق", "سابقه",
    "اسبوع", "شهر", "سنه", "ايام", "ساعه", "ساعات", "دقيقه", "دقايق",
}

FILLER_BASES = {
    "طب", "طيب", "تمام", "اوك", "اوكي", "ماشي", "بس", "يعني", "كده", "كدا",
    "حاجه", "لو", "سمحت", "فضلك", "رجاء",
    # Copulas, pronouns, prepositions, and discourse fillers that do not turn a
    # broad latest-news phrase into a topic-specific question.
    "هو", "هي", "هم", "هما", "فيه", "فيها", "فيهم", "في", "عن",
    "حول", "بشان", "لي", "اللي", "تي", "التي", "ذي", "الذي", "ذين", "الذين",
    "دلوقتي", "دلوقت", "بقي", "كمان", "ايضا", "عاجل", "عاجله",
    "يحدث", "بيحدث", "حصل", "بيحصل", "جديد",
    # Conversational framing verbs/adjectives that express user intent rather than subject.
    "اعرف", "ممكن", "تقولي", "قولي", "حدثني", "كلمني", "عرفني", "اخبرني",
    "عامل", "عامله", "تسير", "يسير", "متعلقه", "متعلق", "بتواجه", "تواجه", "يواجه",
    "دورلي", "دور", "ابحث", "هاتلي", "اشوف", "بتشرح", "تشرح", "يشرح",
    "فتره", "اخيره", "مؤخرا",
}

BARE_FRAGMENTS = {
    "اخر", "احدث", "محتاج", "ما", "ماذا", "ليه", "لماذا", "كيف", "ازاي",
    "متي", "امتي", "اين", "فين", "من", "مين", "هل", "كم", "كام", "ايه",
    "اي", "اخبار", "خبر", "جديد", "جديده", "مستجد", "مستجدات", "تطور",
    "تطورات", "حدث", "احداث", "تمام", "طيب", "بس", "يعني", "محتاج4",
}

# Words that are useful for retrieval ranking but do not make an input a
# complete question on their own.
_QUERY_FILLER_BASES = (
    NEWS_NOUN_BASES
    | LATEST_BASES
    | QUESTION_BASES
    | REQUEST_BASES
    | BROAD_SCOPE_BASES
    | DATE_BASES
    | FILLER_BASES
    | {"هل", "هلا", "لو", "سمعت", "اعرف", "اريد", "يريد", "تريد"}
)

# Broad news domains. These are deliberately independent of the article
# category because a newspaper can file a weather or family-law story under
# "سياسة"; a domain question such as "أحوال مصر السياسية" must still exclude
# those stories as off-domain.
NEWS_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "politics": (
        "سياسه", "سياسي", "سياسيه", "حكومه", "حكومي", "حكوميه",
        "برلمان", "برلماني", "رئاسه", "رئاسي", "رئيس", "رئيسه",
        "وزير", "وزاره", "وزاري", "انتخاب", "انتخابات", "حزب",
        "احزاب", "دبلوماس", "دبلوماسيه", "علاقات", "مجلس", "معارضه",
        "تحالف", "سياديه", "خارجيه", "داخليه", "قضائ", "قضاء",
    ),
    "economy": (
        "اقتصاد", "اقتصادي", "اقتصاديه", "اسعار", "سعر", "ذهب", "دهب",
        "دولار", "بورصه", "بنك", "بنوك", "استثمار", "صادرات", "واردات",
        "موازنه", "تضخم", "جنيه", "تمويل", "تجاره", "صناعه", "عقار",
        "اسكان", "تموين", "دعم", "رسوم", "ضرائب", "جمارك",
    ),
    "society": (
        "مجتمع", "اجتماعي", "اجتماعيه", "اجتماعيا", "تعليم", "تعليمي", "تعليميه",
        "معيشه", "مواطن", "مواطنين", "تضامن", "معاش", "اسره", "مراه",
        "طفل", "اطفال", "هجره", "سكان", "خدمات", "مدارس", "مدرسه",
        "جامعات", "جامعه", "ثانويه", "مناهج", "امتحان", "امتحانات",
        "اسعار الخدمات", "شارع مصري", "الشارع المصري", "نبض الشارع", "راي عام",
    ),
    "health": (
        "صحه", "صحي", "صحيه", "مستشفي", "مستشفيات", "رعايه صحيه",
        "دواء", "ادويه", "اطباء", "تمريض", "علاج", "لقاح", "وباء", "طبي", "طبيه",
    ),
    "sports": (
        "رياضه", "رياضي", "رياضيه", "مباراه", "مباريات", "منتخب",
        "دوري", "كره", "لاعب", "لاعبين", "اهلي", "زمالك", "اولمبياد",
        "بطوله", "ملعب", "مدرب",
    ),
}

DOMAIN_CATEGORY: dict[str, str] = {
    "politics": "سياسة",
    "economy": "اقتصاد",
    "society": "مجتمع",
    "health": "صحة",
    "education": "تعليم",
    "sports": "رياضة",
}

DOMAIN_LABELS_AR: dict[str, str] = {
    "politics": "السياسية",
    "economy": "الاقتصادية",
    "society": "الاجتماعية",
    "health": "الصحية",
    "education": "التعليمية",
    "sports": "الرياضية",
}

_DOMAIN_STOPWORDS = {
    "مصر", "مصريه", "مصري", "مصريين", "مواطن", "مواطنين", "يوم", "نهارده", "ان", "حاليا",
    "اخبار", "احوال", "اوضاع", "مستجدات", "تطورات", "ملخص", "موجز",
    "وضع", "حاله", "حال", "عن", "في", "من", "علي", "الي", "هو", "هي",
    "ماذا", "ما", "ايه", "طب", "طيب", "بس", "كمان", "ايضا",
    "نفس", "نفسه", "نفسها", "قطاع", "القطاع",
    "بلاد", "بلد", "للبلاد",
    "مشاكل", "مشكله", "قضايا", "قضيه", "تحديات", "تحدي", "ابرز", "اهم", "اخر",
    "فتره", "اخيره", "مؤخرا",
}

# Words that name a whole sector rather than a concrete subject. They are a
# subset of ``NEWS_DOMAIN_KEYWORDS``: club names, competitions, institutions,
# and other domain-adjacent entities stay concrete because a question about
# them ("أخبار الأهلي", "مباريات الدوري") must not be widened into a generic
# sector digest.
_GENERIC_DOMAIN_BASES = frozenset({
    "سياسه", "سياسي", "سياسيه", "سياسيا",
    "اقتصاد", "اقتصادي", "اقتصاديه", "اقتصاديا",
    "مجتمع", "اجتماعي", "اجتماعيه", "اجتماعيا",
    "تعليم", "تعليمي", "تعليميه", "تعليميا",
    "صحه", "صحي", "صحيه", "صحيا", "مستشفيات",
    "رياضه", "رياضي", "رياضيه", "رياضيا",
    "خارجيه", "علاقات دوليه", "شؤون خارجيه",
})


_ENGLISH_DOMAIN_CUES: dict[str, tuple[str, ...]] = {
    "economy": ("economy", "economic", "inflation", "currency", "exchange rate", "market", "gold price", "fuel price"),
    "health": ("health", "healthcare", "hospital", "hospitals", "medical", "medicine", "doctor"),
    "politics": ("politics", "political", "government", "cabinet", "parliament", "president", "minister"),
    "sports": ("sports", "football", "match", "league", "ahly", "zamalek", "coach", "player"),
    "society": ("society", "social", "pension", "pensions", "living", "housing", "education", "school", "schools", "university", "universities"),
}

_ENGLISH_TO_ARABIC_SUBJECT_MAP: tuple[tuple[str, str], ...] = (
    ("economic situation", "الوضع الاقتصادي"),
    ("economy", "الاقتصاد"),
    ("economic", "الاقتصادي"),
    ("healthcare", "الصحة"),
    ("health", "الصحة"),
    ("education", "التعليم"),
    ("politics", "السياسة"),
    ("political", "السياسي"),
    ("sports", "الرياضة"),
    ("egypt", "مصر"),
    ("egyptian", "المصري"),
    ("gaza", "غزة"),
    ("fuel", "الوقود"),
    ("gold", "الذهب"),
    ("weather", "الطقس"),
)

_CHANNEL_AND_PUBLISHER_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("إكسترا نيوز", ("اكسترا نيوز", "extra news", "extranews")),
    ("القاهرة الإخبارية", ("القاهره الاخباريه", "cairo news", "alqahera news")),
    ("العربية", ("العربيه", "alarabiya", "al arabiya")),
    ("الجزيرة", ("الجزيره", "aljazeera", "al jazeera")),
    ("صدى البلد", ("صدي البلد", "sada elbalad", "elbalad")),
    ("اليوم السابع", ("اليوم السابع", "youm7")),
    ("المصري اليوم", ("المصري اليوم", "almasry alyoum")),
    ("الشروق", ("الشروق", "shorouk")),
    ("مصراوي", ("مصراوي", "masrawy")),
    ("القاهرة 24", ("القاهره 24", "cairo 24", "cairo24")),
    ("الوطن", ("الوطن", "elwatan")),
    ("الأهرام", ("الاهرام", "ahram")),
    ("سكاي نيوز عربية", ("سكاي نيوز", "sky news")),
    ("بي بي سي", ("بي بي سي", "bbc")),
    ("أون", ("قناه اون", "on tv", "ontv")),
    ("دي إم سي", ("دي ام سي", "dmc")),
    ("سي بي سي", ("سي بي سي", "cbc")),
    ("إم بي سي مصر", ("ام بي سي مصر", "mbc masr")),
)


def detect_channel_or_publisher(text: str) -> str | None:
    """Return canonical channel or newspaper name if explicitly requested."""
    norm = normalize_query_text(text)
    if not norm:
        return None
    for canonical, aliases in _CHANNEL_AND_PUBLISHER_ALIASES:
        for alias in aliases:
            if alias in norm:
                return canonical
    return None


def detect_resource_intent(text: str) -> tuple[str, str, str | None]:
    """Detect requested media resource type, sub-intent, and source/channel constraint.

    Returns ``(requested_source_type, media_subintent, channel_or_publisher)``
    where ``requested_source_type`` is ``'video'``, ``'article'``, or ``'any'``.
    """
    norm = normalize_query_text(text)
    channel = detect_channel_or_publisher(text)
    if not norm:
        return "any", "general", channel

    has_video = bool(
        re.search(
            r"(?:فيديو(?:هات)?|يوتيوب|مقطع|مقاطع|لقاء(?:ات)?|مقابل(?:ه|ات)|وثائقي(?:ات)?|"
            r"بث\s+مباشر|تقرير\s+مصور|تقارير\s+مصوره|videos?\b|youtube\b|interviews?\b|documentar(?:y|ies)\b)",
            norm,
        )
    )
    has_article = bool(
        re.search(
            r"(?:مقال(?:ات)?|صحف|صحيفه|جرائد|جريده|تقارير\s+صحفيه|تقرير\s+صحفي|تغطيه\s+صحفيه|"
            r"articles?\b|newspapers?\b|newspaper\s+reports?\b|press\s+reports?\b)",
            norm,
        )
    )

    if has_video and not has_article:
        requested = "video"
    elif has_article and not has_video:
        requested = "article"
    else:
        requested = "any"

    if re.search(r"(?:بتشرح|تشرح|يشرح|شرح|تفسير|explain(?:ing|s)?\b)", norm):
        subintent = "explanation"
    elif re.search(r"(?:لقاء(?:ات)?|مقابل(?:ه|ات)|حوار(?:ات)?|interviews?\b)", norm):
        subintent = "interview"
    elif re.search(r"(?:تصريح(?:ات)?|بيان(?:ات)?|statements?\b)", norm):
        subintent = "statement"
    elif re.search(r"(?:تقرير|تقارير|وثائقي(?:ات)?|reports?\b|documentar(?:y|ies)\b)", norm):
        subintent = "report"
    else:
        subintent = "general"

    return requested, subintent, channel


def strip_conversational_framing(text: str) -> str:
    """Remove conversational request/media framing while preserving subject entities."""
    cleaned = normalize_query_text(text)
    if not cleaned:
        return ""
    cleaned = re.sub(
        r"\b(?:find|show me|tell me about|give me|search for|looking for|videos? explaining|videos? about|"
        r"newspaper reports? about|articles? about|reports? about|latest|recent|what is|how is)\b",
        " ",
        cleaned,
    )
    # Strip Arabic conversational & media request prefixes/phrases with word boundaries.
    cleaned = re.sub(
        r"(?<![\w\u0600-\u06FF])(?:"
        r"عايز اعرف|عايزه اعرف|عاوز اعرف|عاوزه اعرف|محتاج اعرف|اريد ان اعرف|ممكن تقولي|ممكن اعرف|حدثني عن|كلمني عن|"
        r"هاتلي|دورلي علي|دورلي على|ابحث عن|عايز اشوف|عاوز اشوف|عايزه|عاوزه|عايز|عاوز|ممكن|"
        r"فيديوهات بتشرح|فيديوهات عن|مقاطع فيديو عن|ابرز فيديوهات|تقارير اخباريه عن|تقارير صحفيه عن|مقالات عن|"
        r"عامل ايه|عامله ايه|في الفتره الاخيره|اللي بتواجه|التي تواجه|المتعلقه ب|كيف تسير|كيف هو|ما وضع|ما ابرز|ما اهم|ايه اهم"
        r")(?![\w\u0600-\u06FF])",
        " ",
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _english_to_arabic_hint(text: str) -> str:
    norm = normalize_query_text(text)
    if not re.search(r"[a-z]", norm):
        return norm
    mapped = norm
    for eng, ar in _ENGLISH_TO_ARABIC_SUBJECT_MAP:
        mapped = re.sub(rf"\b{re.escape(eng)}\b", ar, mapped)
    return re.sub(r"\s+", " ", mapped).strip()


def classify_news_domain(text: str) -> str | None:
    """Return ``politics``/``economy``/``society``/``health``/``education``/``sports`` when clear.

    The classifier is deterministic and based on normalized Arabic stems (and
    English domain cues). It returns the domain with the strongest keyword
    overlap, so a question that mentions both "الاقتصاد" and "الرياضة" is not
    silently forced into the first dictionary entry.
    """
    normalized = normalize_query_text(text)
    if not normalized:
        return None
    best_domain: str | None = None
    best_score = 0
    for domain, keywords in NEWS_DOMAIN_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword in normalized:
                score += 1
        for eng_kw in _ENGLISH_DOMAIN_CUES.get(domain, ()):
            if re.search(rf"\b{re.escape(eng_kw)}\b", normalized):
                score += 1
        if score > best_score:
            best_domain = domain
            best_score = score
    return best_domain


def is_broad_domain_request(text: str) -> bool:
    """True for overview questions such as ``أحوال مصر السياسية``.

    A specific subject question (``سعر الذهب اليوم``, ``مباراة الأهلي``, or
    ``آخر تطورات صفقة انتقال لاعب إلى الدوري الياباني``) is not broad even
    when it contains an overview word such as ``تطورات`` or ``أخبار``. The
    overview markers are removed as query fillers first; only a question that
    has no concrete content left after removing them and the generic sector
    words is a genuine domain overview.
    """
    normalized = normalize_query_text(text)
    if is_gold_price_question(normalized):
        return False
    if not classify_news_domain(normalized):
        return False
    framed = strip_conversational_framing(normalized)
    if re.search(r"[a-z]", framed):
        framed = _english_to_arabic_hint(framed)
    if not framed:
        return True
    framed = re.sub(r"\b(?:the|a|an|in|of|about|for|on|to|s|situation|status|egypt|egyptian)\b", " ", framed).strip()
    def _content_base(token: str) -> str:
        base = base_token(token)
        if not base or base.isdigit():
            return ""
        if base in _QUERY_FILLER_BASES or base in _DOMAIN_STOPWORDS:
            return ""
        # Conjunctions attach directly to interrogatives and overview markers:
        # "وماذا عن الاقتصاد؟" must be treated like "ماذا عن الاقتصاد؟".
        if len(base) >= 3 and base[0] in ("و", "ف"):
            stripped = base[1:]
            if stripped in _QUERY_FILLER_BASES or stripped in _DOMAIN_STOPWORDS:
                return ""
        return base

    content = [
        value
        for token in tokenize_query(framed)
        if (value := _content_base(token))
    ]
    if not content:
        return True
    concrete = [token for token in content if token not in _GENERIC_DOMAIN_BASES]
    # A marker such as "تطورات" only makes the request broad when nothing
    # concrete remains. "تطورات صفقة انتقال لاعب" is a transfer claim, while
    # "تطورات الرياضة" is still a sector overview.
    return not concrete


def is_gold_price_question(text: str) -> bool:
    """True for questions asking for a gold price (not gold history)."""
    normalized = normalize_query_text(text)
    gold = any(term in normalized for term in ("ذهب", "دهب", "عيار"))
    price = any(
        term in normalized
        for term in ("سعر", "اسعار", "بكام", "كام", "سعره", "سعرها", "بكم")
    )
    return bool(gold and price)


# Requested-information relations. The key is the canonical relation; values
# are surface forms and semantically equivalent answer cues. This is a generic
# lexicon, not a topic-specific exception list.
RELATION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "موعد": (
        "موعد", "مواعيد", "توقيت", "توقيتات", "ساعه", "ساعات",
        "جدول", "جداول", "مرحله", "مراحل", "متي", "امتي",
    ),
    "سبب": (
        "سبب", "اسباب", "بسبب", "يرجع", "تعود", "يعود", "جراء", "تفسير",
        "دوافع", "لماذا", "ليه",
    ),
    "نتيجه": (
        "نتيجه", "نتيجة", "نتائج", "فاز", "فوز", "خساره", "خسارة", "تعادل",
        "هدف", "اهداف", "أهداف", "انتهت", "حسم", "تاهل", "تأهل", "صعد", "ودع",
    ),
    "موقف": (
        "موقف", "مواقف", "رد", "ردود", "يرفض", "رفض", "يرحب", "ترحيب",
        "يدين", "ادانه", "إدانة", "يدعم", "دعم", "يعارض", "معارضه", "معارضة",
        "قال", "صرح", "اكد", "أكد", "اوضح", "أوضح", "اعلن", "أعلن",
    ),
    "تفاصيل": (
        "تفاصيل", "ملابسات", "حيثيات", "كشف", "اوضح", "أوضح", "بيان", "بيانات",
        "تحقيق", "تباشر",
    ),
    "حقيقه": (
        "حقيقه", "حقيقة", "صحه", "صحة", "نفي", "نفى", "تاكيد", "تأكيد",
        "تكذيب", "كذب",
    ),
    "حال": (
        "حال", "حاله", "حالة", "احوال", "أحوال", "وضع", "اوضاع", "أوضاع",
        "ظروف", "اوضاعها", "أوضاعها",
    ),
    "تطور": (
        "تطور", "تطورات", "مستجد", "مستجدات", "جديد", "متابعه", "متابعة",
        "مفاوضات", "اجتماع", "اجراء", "إجراء",
    ),
    "سعر": (
        "سعر", "اسعار", "أسعار", "تكلفه", "تكلفة", "جنيه", "ارتفاع", "انخفاض",
        "غلاء", "قيمه", "قيمة", "عيار",
    ),
    "عدد": (
        "عدد", "اعداد", "أعداد", "احصائيات", "إحصائيات", "كم", "كام",
        "مليون", "الف", "ألف", "نسبه", "نسبة",
    ),
    "مكان": (
        "مكان", "موقع", "اين", "أين", "فين",
    ),
    "شخص": (
        "من", "مين", "مسؤول", "مسئول", "مصدر", "وزير", "رئيس", "قيادي",
        "اسم", "متحدث", "نائب",
    ),
    "طريقه": (
        "طريقه", "طريقة", "كيف", "ازاي", "إزاي", "اليه", "آلية", "كيفيه",
        "كيفية", "عبر", "بواسطه", "بواسطة", "بنظام", "باستخدام",
    ),
    "حدث": (
        "حدث", "احداث", "أحداث", "حادث", "حادثه", "حادثة", "وقع", "وقعت",
        "شهد", "شهدت", "لقي", "لقيت", "وفاة", "وفاه", "اصابه", "إصابة",
        "حريق", "انفجار", "سقوط", "سقط",
    ),
    "اعلان": (
        "اعلن", "اعلنت", "اعلان", "إعلان", "قرار", "قرارات", "اصدر", "أصدر",
        "وافق", "موافقه", "موافقة", "رفض",
    ),
}

# Answer cues that are useful for evidence matching but are too ambiguous to
# use when deciding what relation the question asks for. For example,
# "يعمل" can describe a schedule ("متى يعمل المترو؟") or a mechanism
# ("كيف يعمل المترو؟"), so it must not add a schedule relation by itself.
RELATION_EVIDENCE_EXTRAS: dict[str, tuple[str, ...]] = {
    "موعد": (
        "يعمل", "تعمل", "تشغيل", "افتتاح", "بدء", "انطلاق", "يبدا", "تبدا",
        "ينطلق", "تنطلق", "يفتتح", "تفتتح", "صباحا", "مساء", "غدا", "بكره",
    ),
    "سبب": (
        "لان", "بسبب", "جراء", "نتيجه", "نتيجة", "يرجع", "تعود", "يعود", "تفسير",
        "دوافع", "تسبب", "تسبت", "تأثر", "تأثرت", "تأثير", "تأثيرات", "تاثير",
        "تاثيرات",
    ),
    "نتيجه": ("حسم", "تاهل", "صعد", "ودع", "انتهت"),
    "موقف": ("قال", "صرح", "اكد", "اوضح", "اعلن", "شدد", "اشار", "نفي", "رحب", "ادان", "دعم", "رفض", "هدد"),
    "عدد": ("نسبه", "بالميه", "في الميه", "بالمئة"),
    "مكان": ("داخل", "بجوار", "امام", "بالقرب", "قرب"),
    "شخص": (
        "مدرب", "حارس", "حراس", "لاعب", "منتخب", "نادي", "فريق", "بطل", "نجم",
        "اسطوره", "فنان", "ممثل", "مخرج", "مغني", "موسيقار", "كاتب", "اديب",
        "شاعر", "اعلامي", "صحفي", "مذيع", "مقدم", "صانع محتوي", "صانع المحتوي",
        "بلوجر", "يوتيوبر", "مؤثر", "كوميدي", "خبير", "محلل", "دكتور", "طبيب",
        "استاذ", "عالم", "مهندس", "محامي", "مدير", "مؤسس", "رجل اعمال",
        "رجل الاعمال", "سفير", "محافظ", "قائد", "عضو", "شخصيه", "سيره", "ولد",
        "تولي", "يشغل", "يعمل",
    ),
    "طريقه": ("من خلال", "باستخدام", "عن طريق"),
}

# These surface forms identify the requested relation in the question but are
# not answer cues. "متى" asks for a time; it is not evidence that a time was
# given. The same applies to the other interrogatives.
_QUESTION_ONLY_RELATION_CUES = {
    "متي", "امتي", "ليه", "لماذا", "اين", "فين", "من", "مين", "كيف",
    "ازاي", "إزاي", "كم", "كام",
}

_RELATION_LOOKUP: dict[str, str] = {}
_NORMALIZED_RELATION_VARIANTS: dict[str, tuple[str, ...]] = {}
for _canonical, _variants in RELATION_SYNONYMS.items():
    normalized_variants: list[str] = []
    for _variant in _variants:
        _normalized = base_token(_variant)
        if not _normalized:
            continue
        if _normalized not in normalized_variants:
            normalized_variants.append(_normalized)
        _RELATION_LOOKUP.setdefault(_normalized, _canonical)
        # Handle common tanween/case endings such as قراراً -> قرارا -> قرار.
        if len(_normalized) > 4 and _normalized.endswith("ا"):
            _trimmed = _normalized[:-1]
            _RELATION_LOOKUP.setdefault(_trimmed, _canonical)
    # Evidence-only cues are never used to infer the requested relation.
    for _variant in RELATION_EVIDENCE_EXTRAS.get(_canonical, ()):
        _normalized = base_token(_variant)
        if _normalized and _normalized not in normalized_variants:
            normalized_variants.append(_normalized)
    _NORMALIZED_RELATION_VARIANTS[_canonical] = tuple(normalized_variants)


def relation_for_token(token: str) -> str | None:
    """Return the canonical requested-information relation for a token."""
    value = base_token(token)
    if not value:
        return None
    canonical = _RELATION_LOOKUP.get(value)
    if canonical:
        return canonical
    if len(value) > 4 and value.endswith("ا"):
        return _RELATION_LOOKUP.get(value[:-1])
    return None


def relation_terms_for_text(text: str) -> tuple[str, ...]:
    """Return canonical relation tags found in text, preserving order."""
    found: list[str] = []
    normalized = normalize_query_text(text)
    for index, token in enumerate(tokenize_query(normalized)):
        # "من" is a who-question word only at the start ("من الرئيس؟"). In
        # "من وقف إطلاق النار" it is the preposition "from" and must not add a
        # person relation.
        if base_token(token) == "من" and index > 0:
            continue
        # "صحة" in "قطاع الصحة" / "وزارة الصحة" / "أخبار الصحة والمستشفيات" is the
        # health sector, NOT a fact-check/truth ("حقيقة") relation.
        if base_token(token) == "صحه" and any(
            cue in normalized for cue in ("قطاع الصحه", "وزاره الصحه", "مستشفي", "رعايه صحيه", "اخبار الصحه", "مجال الصحه")
        ):
            continue
        canonical = relation_for_token(token)
        if canonical and canonical not in found:
            found.append(canonical)
    # Multi-word variants are checked against the normalized phrase.
    for canonical, variants in _NORMALIZED_RELATION_VARIANTS.items():
        if canonical in found:
            continue
        if any(" " in variant and variant in normalized for variant in variants):
            found.append(canonical)
    return tuple(found)


_NUMBER_WORD_RE = re.compile(
    r"(?<![\w])(?:واحد|اثنان|اثنين|ثلاث|ثلاثه|ثلاثة|اربع|اربعه|أربع|أربعة|"
    r"خمس|خمسه|خمسة|ست|سته|ستة|سبع|سبعه|سبعة|ثمان|ثمانيه|ثمانية|تسع|"
    r"تسعه|تسعة|عشر|عشره|عشرة|عشرات|مئات|مليون|مليونان|ملايين|الف|ألف|"
    r"الاف|آلاف|مليار|مليارات|نصف|ثلث|ربع)(?![\w])"
)


def relation_matches_text(canonical: str, normalized_text: str) -> bool:
    """True when text contains an answer cue for a requested relation.

    Question-only words such as ``متى`` or ``من`` are deliberately ignored:
    they identify the requested relation but cannot satisfy it.
    """
    if not canonical or not normalized_text:
        return False
    if canonical == "عدد":
        if re.search(r"\d", normalized_text) or _NUMBER_WORD_RE.search(normalized_text):
            return True
    for variant in _NORMALIZED_RELATION_VARIANTS.get(canonical, ()):
        if not variant or variant in _QUESTION_ONLY_RELATION_CUES:
            continue
        if " " in variant:
            if variant in normalized_text:
                return True
            continue
        if len(variant) <= 4:
            if re.search(
                rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(variant)}(?![\w])",
                normalized_text,
            ):
                return True
        elif variant in normalized_text:
            return True
    return False


def meaningful_query_tokens(text: str) -> list[str]:
    """Return content-bearing tokens after removing fillers and question words."""
    cleaned = _PHRASE_FILLERS_RE.sub(" ", normalize_query_text(text))
    result: list[str] = []
    for token in tokenize_query(cleaned):
        if token.isdigit():
            continue
        base = base_token(token)
        if not base or len(base) < 2:
            continue
        if base in _QUERY_FILLER_BASES or token in _QUERY_FILLER_BASES:
            continue
        # Conjunction-prefixed interrogatives/fillers ("وما", "وهل", "وكم", "فما", "فهل").
        if len(base) >= 3 and base[0] in ("و", "ف") and base[1:] in _QUERY_FILLER_BASES:
            continue
        if base not in result:
            result.append(base)
    return result


# ---------------------------------------------------------------------------
# Intent helpers
# ---------------------------------------------------------------------------

_LATEST_PATTERNS = (
    r"(?:ما|ماذا|ايه|إيه)\s+(?:هو\s+)?(?:الجديد|جديد)",
    r"(?:ماذا|ايه|إيه)\s+(?:يحدث|بيحدث)\s*(?:الان|الآن)?",
    r"(?:اخر|احدث|اهم|ابرز|ملخص|خلاصه|موجز)\s+(?:ال)?(?:اخبار|تطورات|مستجدات|احداث|جديد)",
    r"(?:ملخص|خلاصه|موجز)\s+(?:اخر|احدث|ال)?\s*(?:اخبار|تطورات|مستجدات|احداث)",
    r"(?:مستجدات|تطورات)\s+(?:الاحداث|الاوضاع|الاخبار)",
    r"(?:اخبار|احداث)\s+(?:مصر|اليوم|الان|الراهنه|المحليه)",
    r"(?:ما|ماذا)\s+(?:اخر|احدث)\s+(?:الاخبار|التطورات|المستجدات|الاحداث)",
)


def is_latest_news_request(text: str) -> bool:
    """Recognize broad Arabic requests for latest news or developments.

    The check is lexical and generic. A request that contains a specific
    subject, governorate, category, or source is not broad and returns False.
    """
    normalized = normalize_query_text(text)
    tokens = tokenize_query(normalized)
    if not tokens:
        return False
    bases = [base_token(token) for token in tokens]
    if meaningful_query_tokens(normalized):
        return False
    if len(tokens) == 1 and bases[0] == "جديد":
        return False
    joined = " ".join(tokens)
    if any(re.search(pattern, joined) for pattern in _LATEST_PATTERNS):
        return True
    has_news = any(base in NEWS_NOUN_BASES for base in bases)
    has_latest = any(base in LATEST_BASES for base in bases)
    has_request = any(base in QUESTION_BASES or base in REQUEST_BASES for base in bases)
    has_broad_scope = any(base in BROAD_SCOPE_BASES for base in bases)
    if not has_news:
        return False
    return bool(has_latest or has_request or has_broad_scope)


def is_event_description_question(text: str) -> bool:
    """True when the user asks what happened in a specific incident.

    These are event questions, not requests for the latest news. Without an
    explicit date they should not start at the 7-day latest-news window; an
    eight-day-old event video is still the correct evidence.
    """
    normalized = normalize_query_text(text)
    if not normalized:
        return False
    return any(
        pattern in normalized
        for pattern in (
            "ما الذي حدث",
            "ماذا حدث",
            "ما حدث",
            "الذي حدث",
            "ما الذي جرى",
            "ماذا جرى",
            "ما جرى",
            "ما الذي جري",
            "ماذا جري",
            "ما جري",
            "ما الذي وقع",
            "ماذا وقع",
            "ما وقع",
        )
    )


def _looks_like_latin_gibberish(token: str) -> bool:
    value = token.lower()
    if not re.fullmatch(r"[a-z]+", value):
        return False
    if value in {"news", "egypt", "cairo", "gaza", "youtube", "weather", "sports"}:
        return False
    if len(value) < 5:
        return False
    if not re.search(r"[aeiouy]", value):
        return True
    if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", value):
        return True
    if re.search(r"(.)\1{2,}", value):
        return True
    return False


# Arabic keyboard rows. A run of five or more adjacent keys is a reliable
# signal of a keyboard mash rather than an Arabic word.
_ARABIC_KEYBOARD_ROWS = (
    "شسيبلاتنمك",
    "ضصثقفغعهخحجد",
    "ئءؤرلاىةوزظ",
    "ذةوزظ",
)


def _looks_like_arabic_gibberish(token: str) -> bool:
    value = base_token(token)
    if len(value) < 5:
        return False
    if len(set(value)) <= 2:
        return True
    for row in _ARABIC_KEYBOARD_ROWS:
        for start in range(max(0, len(row) - 4)):
            if row[start:start + 5] in value:
                return True
    return False


def classify_incomplete_query(text: str) -> tuple[str | None, str | None]:
    """Return ``(intent, reason)`` for invalid or ambiguous input.

    ``invalid_question`` means the user did not provide a complete request.
    ``ambiguous_clarification`` means there is a topic but no clear requested
    information. Both are returned before retrieval or consent creation.
    """
    normalized = normalize_query_text(text)
    if is_latest_news_request(normalized):
        return None, None
    # A recognized historical-event name/date is a complete archive query even
    # without a verb: "25 يناير" or "ثورة 25 يناير".
    if is_historical_event_reference(normalized):
        return None, None
    tokens = tokenize_query(normalized)
    if not tokens:
        return "invalid_question", "empty"
    if not re.search(r"[A-Za-z\u0600-\u06FF]", normalized):
        return "invalid_question", "no_letters"
    if all(token.isdigit() for token in tokens):
        return "invalid_question", "numbers_only"

    bases = [base_token(token) for token in tokens]
    if all(base in BARE_FRAGMENTS or token.isdigit() for base, token in zip(bases, tokens)):
        return "invalid_question", "incomplete_fragment"

    if any(base in REQUEST_BASES for base in bases) and all(
        base in REQUEST_BASES or token.isdigit() for base, token in zip(bases, tokens)
    ):
        return "invalid_question", "request_without_topic"

    meaningful = meaningful_query_tokens(normalized)
    if not meaningful:
        return "invalid_question", "no_content"

    if len(tokens) == 1 and (
        _looks_like_latin_gibberish(tokens[0])
        or _looks_like_arabic_gibberish(tokens[0])
    ):
        return "invalid_question", "gibberish"

    # Conjunctions attach directly to interrogatives in conversational Arabic
    # ("وماذا عن الاقتصاد؟", "فهل ..."). Treat the undecorated word as the
    # question/request marker so a valid follow-up is not rejected as a bare
    # topic.
    has_question_or_request = any(
        base in QUESTION_BASES
        or base in REQUEST_BASES
        or (
            len(base) >= 3
            and base[0] in ("و", "ف")
            and (base[1:] in QUESTION_BASES or base[1:] in REQUEST_BASES)
        )
        for base in bases
    )
    has_relation = any(relation_for_token(token) for token in tokens)
    # "آخر أخبار غزة" has one meaningful topic token but is a complete request
    # because it also carries a news noun/recency marker. A lone topic such as
    # "غزة" or "المونوريل" is the genuinely ambiguous case.
    has_news_context = any(
        base in NEWS_NOUN_BASES or base in LATEST_BASES for base in bases
    )
    if (
        len(meaningful) == 1
        and not has_question_or_request
        and not has_relation
        and not has_news_context
    ):
        sole = meaningful[0]
        compact = re.sub(r"\s+", "", normalized)
        # Opaque identifiers/codes (e.g. video IDs, test tokens) are not natural
        # language questions, but blocking them breaks explicit ID lookups.
        if re.search(r"[a-z]", compact) and re.search(r"\d", compact):
            return None, None
        if re.fullmatch(r"[a-z0-9_-]{6,}", compact) and ("-" in compact or "_" in compact):
            return None, None
        if re.search(r"[a-z]", sole) and re.search(r"\d", sole):
            return None, None
        return "ambiguous_clarification", "bare_topic"

    return None, None


# Inputs made only of these fragments are incomplete even when the
# conversational layer would otherwise offer a friendly clarification.
HARD_INVALID_FRAGMENTS = {
    "محتاج", "اخر", "احدث", "ما", "ماذا", "ليه", "لماذا", "ايه", "اي",
    "اخبار", "خبر", "جديد", "محتاج4",
}

FORMAL_INVALID_REPLY = "يرجى إدخال سؤال واضح ومكتمل حتى أتمكن من مساعدتك."


def is_hard_invalid_input(text: str) -> bool:
    """True when input must be rejected instead of handled as chitchat.

    This is narrower than :func:`classify_incomplete_query`; it protects the
    required invalid fragments from the conversational fast path. A bare topic
    such as ``غزة`` is not hard-invalid, but it is still ambiguous and is
    clarified before retrieval.
    """
    normalized = normalize_query_text(text)
    if is_latest_news_request(normalized):
        return False
    tokens = tokenize_query(normalized)
    if not tokens:
        return True
    if not re.search(r"[A-Za-z\u0600-\u06FF]", normalized):
        return True
    if all(token.isdigit() for token in tokens):
        return True
    if len(tokens) == 1 and (
        _looks_like_latin_gibberish(tokens[0])
        or _looks_like_arabic_gibberish(tokens[0])
    ):
        return True
    bases = [base_token(token) for token in tokens]
    return all(
        base in HARD_INVALID_FRAGMENTS or token.isdigit()
        for base, token in zip(bases, tokens)
    )


def ambiguous_topic(text: str) -> str:
    """Return the most likely topic token for a focused clarification."""
    meaningful = meaningful_query_tokens(text)
    return meaningful[0] if meaningful else ""


_DOMAIN_SEARCH_FORMULATIONS: dict[str, tuple[str, ...]] = {
    "economy": (
        "الوضع الاقتصادي في مصر",
        "أخبار الاقتصاد المصري والتضخم وسعر الصرف",
        "قرارات البنك المركزي والاستثمار في مصر",
    ),
    "health": (
        "أخبار الصحة والمستشفيات في مصر",
        "وزارة الصحة المصرية والتحديات الصحية",
    ),
    "education": (
        "أخبار التعليم والمدارس في مصر",
        "وزارة التربية والتعليم وقضايا التعليم المصري",
    ),
    "politics": (
        "أخبار السياسة والحكومة في مصر",
        "قرارات مجلس الوزراء والبرلمان المصري",
    ),
    "society": (
        "الأوضاع الاجتماعية والمعيشة في مصر",
        "الحماية الاجتماعية والتموين والمعاشات في مصر",
    ),
    "sports": (
        "أخبار الرياضة المصرية",
        "الدوري المصري والمنتخب الوطني",
    ),
}


def generate_search_formulations(
    text: str,
    *,
    domain: str | None = None,
    broad_domain: bool = False,
    channel: str | None = None,
) -> tuple[str, ...]:
    """Generate clean, semantically equivalent Arabic search queries."""
    formulations: list[str] = []

    def _add(q: str) -> None:
        cleaned = re.sub(r"\s+", " ", str(q or "")).strip()
        if cleaned and cleaned not in formulations:
            formulations.append(cleaned)

    if broad_domain and domain and domain in _DOMAIN_SEARCH_FORMULATIONS:
        norm_text = normalize_query_text(text)
        if domain == "society" and any(
            kw in norm_text for kw in ("تعليم", "مدارس", "مدرسه", "جامعات", "جامعه", "education")
        ):
            for base_q in _DOMAIN_SEARCH_FORMULATIONS["education"]:
                _add(f"{base_q} {channel}".strip() if channel else base_q)
        else:
            for base_q in _DOMAIN_SEARCH_FORMULATIONS[domain]:
                _add(f"{base_q} {channel}".strip() if channel else base_q)
    else:
        framed = strip_conversational_framing(text)
        if re.search(r"[a-z]", framed):
            framed = _english_to_arabic_hint(framed)
        framed = re.sub(r"\b(?:the|a|an|in|of|about|for|on|to|s)\b", " ", framed).strip()
        if framed:
            _add(framed)
        norm = normalize_query_text(text)
        if norm and norm != framed:
            _add(norm)
    return tuple(formulations[:4])


@dataclass(frozen=True)
class QueryUnderstanding:
    """Deterministic semantic summary used by router, retrieval, discovery, and tracing."""

    normalized: str
    intent: str
    reason: str = ""
    meaningful_tokens: tuple[str, ...] = ()
    relation_terms: tuple[str, ...] = ()
    domain: str | None = None
    broad_domain: bool = False
    requested_source_type: str = "any"
    media_subintent: str = "general"
    channel_or_publisher: str | None = None
    query_type: str = "specific_fact"
    search_formulations: tuple[str, ...] = ()


def understand_query(text: str) -> QueryUnderstanding:
    """Classify one query without external calls."""
    normalized = normalize_query_text(text)
    domain = classify_news_domain(normalized)
    broad_domain = is_broad_domain_request(normalized)
    requested_source_type, media_subintent, channel = detect_resource_intent(text)
    formulations = generate_search_formulations(
        text, domain=domain, broad_domain=broad_domain, channel=channel
    )
    if requested_source_type in {"video", "article"}:
        query_type = "media_resource"
    elif media_subintent == "explanation":
        query_type = "explanation"
    elif broad_domain:
        query_type = "summary"
    elif is_latest_news_request(normalized):
        query_type = "latest_news"
    else:
        query_type = "specific_fact"

    if is_latest_news_request(normalized):
        return QueryUnderstanding(
            normalized=normalized,
            intent="latest_news",
            reason="broad_latest_request",
            meaningful_tokens=tuple(meaningful_query_tokens(normalized)),
            relation_terms=relation_terms_for_text(normalized),
            domain=domain,
            broad_domain=broad_domain,
            requested_source_type=requested_source_type,
            media_subintent=media_subintent,
            channel_or_publisher=channel,
            query_type=query_type,
            search_formulations=formulations,
        )
    intent, reason = classify_incomplete_query(normalized)
    if intent:
        return QueryUnderstanding(
            normalized=normalized,
            intent=intent,
            reason=reason or "",
            meaningful_tokens=tuple(meaningful_query_tokens(normalized)),
            relation_terms=relation_terms_for_text(normalized),
            domain=domain,
            broad_domain=broad_domain,
            requested_source_type=requested_source_type,
            media_subintent=media_subintent,
            channel_or_publisher=channel,
            query_type=query_type,
            search_formulations=formulations,
        )
    return QueryUnderstanding(
        normalized=normalized,
        intent="specific_news",
        reason="complete_request",
        meaningful_tokens=tuple(meaningful_query_tokens(normalized)),
        relation_terms=relation_terms_for_text(normalized),
        domain=domain,
        broad_domain=broad_domain,
        requested_source_type=requested_source_type,
        media_subintent=media_subintent,
        channel_or_publisher=channel,
        query_type=query_type,
        search_formulations=formulations,
    )


__all__ = [
    "DOMAIN_CATEGORY",
    "DOMAIN_LABELS_AR",
    "FORMAL_INVALID_REPLY",
    "HARD_INVALID_FRAGMENTS",
    "NEWS_DOMAIN_KEYWORDS",
    "QueryUnderstanding",
    "RELATION_SYNONYMS",
    "ambiguous_topic",
    "arabic_morphological_variants",
    "base_token",
    "classify_incomplete_query",
    "classify_news_domain",
    "detect_channel_or_publisher",
    "detect_resource_intent",
    "generate_search_formulations",
    "is_broad_domain_request",
    "is_gold_price_question",
    "is_hard_invalid_input",
    "is_latest_news_request",
    "meaningful_query_tokens",
    "normalize_query_text",
    "relation_for_token",
    "relation_matches_text",
    "relation_terms_for_text",
    "strip_conversational_framing",
    "tokenize_query",
    "understand_query",
]
