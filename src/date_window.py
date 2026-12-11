"""Cairo-local date windows for retrieval and YouTube discovery.

The user can select a relative window, a specific local date, or a custom
range.  YouTube's Data API expects UTC RFC3339 bounds, while retrieval stores
Cairo publication dates, so one module owns both conversions.

All parsing is deterministic and side-effect free.  Invalid input raises
``DateWindowError`` with a formal Arabic message that the API can return as a
422 response.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from collections.abc import Mapping
from typing import Any
from zoneinfo import ZoneInfo

CAIRO_TZ = ZoneInfo("Africa/Cairo")
UTC = timezone.utc

_ARABIC_MONTHS: dict[str, int] = {
    "يناير": 1,
    "فبراير": 2,
    "مارس": 3,
    "ابريل": 4,
    "إبريل": 4,
    "ابريل": 4,
    "مايو": 5,
    "يونيو": 6,
    "يونية": 6,
    "يوليو": 7,
    "يولية": 7,
    "اغسطس": 8,
    "أغسطس": 8,
    "سبتمبر": 9,
    "اكتوبر": 10,
    "أكتوبر": 10,
    "نوفمبر": 11,
    "ديسمبر": 12,
}

_DAY_WORDS: dict[str, int] = {
    "الاحد": 6,
    "الأحد": 6,
    "الاثنين": 0,
    "الإثنين": 0,
    "الثلاثاء": 1,
    "الاربعاء": 2,
    "الأربعاء": 2,
    "الخميس": 3,
    "الجمعة": 4,
    "السبت": 5,
}

_NORMALIZED_MONTHS: dict[str, int] = {
    "يناير": 1,
    "فبراير": 2,
    "مارس": 3,
    "ابريل": 4,
    "مايو": 5,
    "يونيو": 6,
    "يونيه": 6,
    "يوليو": 7,
    "يوليه": 7,
    "اغسطس": 8,
    "سبتمبر": 9,
    "اكتوبر": 10,
    "نوفمبر": 11,
    "ديسمبر": 12,
}
_MONTH_NAMES = "|".join(sorted(_NORMALIZED_MONTHS, key=len, reverse=True))

# Egyptian historical events whose day/month is routinely written without a
# year. Parsing "ثورة 25 يناير" as 25 January of the current year is wrong: it
# would search a 2026 news window for a 2011 event. These phrases therefore
# resolve to an unbounded archive window instead of a calendar date.
_HISTORICAL_EVENT_PATTERNS: tuple[str, ...] = (
    r"ثوره\s+(?:25\s+)?يناير",
    r"ثوره\s+(?:30\s+)?يونيو",
    r"ثوره\s+(?:3\s+)?يوليو",
    r"ثوره\s+23\s+يوليو",
    r"ثوره\s+2011",
    r"ثوره\s+2013",
    r"احداث\s+(?:25\s+)?يناير",
    r"احداث\s+(?:30\s+)?يونيو",
    r"يناير\s+2011",
    r"يونيو\s+2013",
    r"جمعه\s+الغضب",
    r"تنحي\s+مبارك",
    r"(?:حرب|نصر|ذكري)\s+(?:6\s+)?اكتوبر",
    r"حرب\s+1973",
)

# Canonical revolution / historical event dates.
_HISTORICAL_DAY_MONTHS: frozenset[tuple[str, str]] = frozenset(
    {
        ("25", "يناير"),
        ("28", "يناير"),
        ("11", "فبراير"),
        ("30", "يونيو"),
        ("3", "يوليو"),
        ("23", "يوليو"),
        ("14", "اغسطس"),
        ("6", "اكتوبر"),
    }
)

def historical_event_anchor(text: str) -> tuple[str | None, str] | None:
    """Return the day/month that identifies a recognized historical event.

    ``ثورة 25 يناير`` returns ``("25", "يناير")`` and ``ثورة يناير`` returns
    ``(None, "يناير")``. The anchor lets retrieval keep the event's date name
    as part of the subject instead of treating it as a time filter, while still
    rejecting unrelated revolutions such as ``الثورة العرابية``.
    """
    if not is_historical_event_reference(text):
        return None
    normalized = _normalize(text)
    for day, month in _HISTORICAL_DAY_MONTHS:
        if re.search(rf"(?<!\d){day}\s+{month}(?!\d)", normalized):
            return (day, month)
    for _day, month in _HISTORICAL_DAY_MONTHS:
        if re.search(rf"(?<!\w){month}(?!\w)", normalized):
            return (None, month)
    return None


_FUTURE_DATE_MARKERS = ("القادم", "القادمه", "المقبل", "المقبله", "الجاي", "السنه الجايه")


def is_historical_event_reference(text: str) -> bool:
    """True when the question names a known Egyptian historical event date.

    An explicit four-digit year always wins, so "25 يناير 2011" remains a
    specific historical date and "25 يناير 2027" remains an explicit (future)
    date. A future marker such as "25 يناير القادم" also opts out.
    """
    normalized = _normalize(text)
    if re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", normalized):
        return False
    if any(marker in normalized for marker in _FUTURE_DATE_MARKERS):
        return False
    if any(re.search(pattern, normalized) for pattern in _HISTORICAL_EVENT_PATTERNS):
        return True
    for day, month in _HISTORICAL_DAY_MONTHS:
        if re.search(rf"(?<!\d){day}\s+{month}(?!\d)", normalized):
            return True
    return False

_PRESET_ALIASES: dict[str, str] = {
    "all": "all",
    "none": "all",
    "historical": "historical",
    "today": "today",
    "last_24h": "last_24h",
    "last_7d": "last_7d",
    "last_30d": "last_30d",
    "yesterday": "yesterday",
    "this_week": "this_week",
    "last_week": "last_week",
    "this_month": "this_month",
    "last_month": "last_month",
    "specific": "specific",
    "custom": "custom",
}

_PRESET_LABELS_AR: dict[str, str] = {
    "all": "كل الأوقات",
    "historical": "حدث تاريخي (كل الأوقات)",
    "today": "اليوم",
    "last_24h": "آخر 24 ساعة",
    "last_7d": "آخر 7 أيام",
    "last_30d": "آخر 30 يومًا",
    "yesterday": "أمس",
    "this_week": "هذا الأسبوع",
    "last_week": "الأسبوع الماضي",
    "this_month": "هذا الشهر",
    "last_month": "الشهر الماضي",
    "specific": "تاريخ محدد",
    "custom": "نطاق زمني مخصص",
}


class DateWindowError(ValueError):
    """Raised when a requested date or range is invalid."""


@dataclass(frozen=True)
class DateWindow:
    preset: str
    date_from: date | None
    date_to: date | None
    published_after: datetime | None
    published_before: datetime | None
    label_ar: str
    interpreted_from_question: bool = False

    @property
    def is_bounded(self) -> bool:
        return self.published_after is not None or self.published_before is not None

    @property
    def retrieval_days(self) -> int | None:
        if not self.date_from or not self.date_to:
            return None
        return max(1, (self.date_to - self.date_from).days + 1)

    def retrieval_kwargs(self) -> dict[str, str | None]:
        return {
            "date_from": self.date_from.isoformat() if self.date_from else None,
            "date_to": self.date_to.isoformat() if self.date_to else None,
            "date_basis": "published_at",
        }

    def discovery_kwargs(self) -> dict[str, str | None]:
        return {
            "published_after": _to_rfc3339(self.published_after),
            "published_before": _to_rfc3339(self.published_before),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "date_from": self.date_from.isoformat() if self.date_from else None,
            "date_to": self.date_to.isoformat() if self.date_to else None,
            "published_after": _to_rfc3339(self.published_after),
            "published_before": _to_rfc3339(self.published_before),
            "label_ar": self.label_ar,
            "interpreted_from_question": self.interpreted_from_question,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DateWindow":
        """Rebuild a window persisted with an approval so delayed jobs keep bounds."""
        def _parse_day(raw: Any) -> date | None:
            if not raw:
                return None
            return date.fromisoformat(str(raw)[:10])

        def _parse_instant(raw: Any) -> datetime | None:
            if not raw:
                return None
            text = str(raw).replace("Z", "+00:00")
            return datetime.fromisoformat(text).astimezone(UTC)

        return cls(
            preset=str(value.get("preset") or "all"),
            date_from=_parse_day(value.get("date_from")),
            date_to=_parse_day(value.get("date_to")),
            published_after=_parse_instant(value.get("published_after")),
            published_before=_parse_instant(value.get("published_before")),
            label_ar=str(value.get("label_ar") or _PRESET_LABELS_AR["all"]),
            interpreted_from_question=bool(value.get("interpreted_from_question")),
        )


def _to_rfc3339(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789"))
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", text).strip()


def _local_start(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=CAIRO_TZ)


def _local_end_exclusive(day: date) -> datetime:
    return _local_start(day + timedelta(days=1))


def _parse_iso_date(text: str) -> date | None:
    match = re.fullmatch(r"\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*", text)
    if not match:
        return None
    return _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _parse_arabic_date(text: str, *, default_year: int) -> date | None:
    normalized = _normalize(text)
    # 3 ديسمبر 2026 / 3 ديسمبر
    match = re.search(rf"(?<!\d)(\d{{1,2}})\s+({_MONTH_NAMES})\s*(\d{{4}})?", normalized)
    if match:
        day = int(match.group(1))
        month = _NORMALIZED_MONTHS.get(match.group(2))
        year = int(match.group(3)) if match.group(3) else default_year
        if month:
            return _safe_date(year, month, day)
    # 3/12/2026 or 3-12-2026
    match = re.search(r"(?<!\d)(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})(?!\d)", normalized)
    if match:
        return _safe_date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
    # 2026/12/3
    match = re.search(r"(?<!\d)(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})(?!\d)", normalized)
    if match:
        return _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    return None


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    first = date(year, month, 1)
    if month == 12:
        next_first = date(year + 1, 1, 1)
    else:
        next_first = date(year, month + 1, 1)
    return first, next_first - timedelta(days=1)


def _start_of_week(day: date) -> date:
    # Egypt's working week starts on Saturday.
    days_since_saturday = (day.weekday() - 5) % 7
    return day - timedelta(days=days_since_saturday)


def _build(
    preset: str,
    date_from: date | None,
    date_to: date | None,
    *,
    now: datetime,
    interpreted: bool = False,
) -> DateWindow:
    if date_from and date_to and date_from > date_to:
        raise DateWindowError("تاريخ البداية يجب أن يسبق تاريخ النهاية أو يساويه.")
    later_than_today = date_to and date_to > now.date()
    if later_than_today:
        raise DateWindowError("لا يمكن اختيار تاريخ في المستقبل.")
    published_after = _local_start(date_from) if date_from else None
    published_before = _local_end_exclusive(date_to) if date_to else None
    if preset == "last_24h":
        published_after = now - timedelta(hours=24)
        published_before = now
        date_from = published_after.astimezone(CAIRO_TZ).date()
        date_to = now.astimezone(CAIRO_TZ).date()
    elif preset == "today":
        published_after = _local_start(now.date())
        published_before = now
        date_from = date_to = now.date()
    elif preset == "yesterday":
        yesterday = now.date() - timedelta(days=1)
        published_after = _local_start(yesterday)
        published_before = _local_start(now.date())
        date_from = date_to = yesterday
    elif preset in {"last_7d", "last_30d"}:
        days = 7 if preset == "last_7d" else 30
        published_after = now - timedelta(days=days)
        published_before = now
        date_from = published_after.astimezone(CAIRO_TZ).date()
        date_to = now.astimezone(CAIRO_TZ).date()
    elif preset == "this_week":
        start = _start_of_week(now.date())
        published_after = _local_start(start)
        published_before = now
        date_from, date_to = start, now.date()
    elif preset == "last_week":
        this_start = _start_of_week(now.date())
        start = this_start - timedelta(days=7)
        end = this_start - timedelta(days=1)
        published_after = _local_start(start)
        published_before = _local_end_exclusive(end)
        date_from, date_to = start, end
    elif preset == "this_month":
        start = now.date().replace(day=1)
        published_after = _local_start(start)
        published_before = now
        date_from, date_to = start, now.date()
    elif preset == "last_month":
        first_this = now.date().replace(day=1)
        last_prev = first_this - timedelta(days=1)
        start = last_prev.replace(day=1)
        published_after = _local_start(start)
        published_before = _local_end_exclusive(last_prev)
        date_from, date_to = start, last_prev
    label = _PRESET_LABELS_AR.get(preset, _PRESET_LABELS_AR["all"])
    return DateWindow(
        preset=preset,
        date_from=date_from,
        date_to=date_to,
        published_after=published_after,
        published_before=published_before,
        label_ar=label,
        interpreted_from_question=interpreted,
    )


def parse_date_window(
    question: str = "",
    *,
    preset: str | None = None,
    date_from: str | date | None = None,
    date_to: str | date | None = None,
    now: datetime | None = None,
) -> DateWindow:
    """Resolve an explicit preset/range first, then Arabic text in the question."""
    current = (now or datetime.now(CAIRO_TZ)).astimezone(CAIRO_TZ)
    normalized_preset = _PRESET_ALIASES.get(str(preset or "").strip().lower(), None)
    normalized_text = _normalize(question)
    interpreted = False

    def _coerce(value: str | date | None) -> date | None:
        if value is None or value == "":
            return None
        if isinstance(value, date):
            return value
        parsed = _parse_iso_date(str(value))
        if parsed is None:
            raise DateWindowError("صيغة التاريخ غير صحيحة. استخدم الصيغة YYYY-MM-DD.")
        return parsed

    explicit_from = _coerce(date_from)
    explicit_to = _coerce(date_to)
    if explicit_from or explicit_to:
        start = explicit_from or explicit_to
        end = explicit_to or explicit_from
        chosen = "specific" if start == end else "custom"
        return _build(chosen, start, end, now=current)

    if normalized_preset and normalized_preset not in {"specific", "custom"}:
        return _build(normalized_preset, None, None, now=current)
    if normalized_preset == "specific":
        raise DateWindowError("يرجى تحديد التاريخ المطلوب.")
    if normalized_preset == "custom":
        raise DateWindowError("يرجى تحديد تاريخ البداية وتاريخ النهاية.")

    # Historical event names are resolved before calendar parsing. "ثورة 25
    # يناير" must search the archive, not 25 January of the current year.
    if is_historical_event_reference(normalized_text):
        return _build("historical", None, None, now=current, interpreted=True)

    # Explicit range: between two parsed dates. Do this before relative words
    # so "اليوم 3 ديسمبر" is treated as a specific date.
    range_match = re.search(
        rf"(?:من|بين)\s+(.+?)\s+(?:الى|الي|و)\s+(.+?)(?:\?|؟|$)", normalized_text
    )
    if range_match:
        first = _parse_arabic_date(range_match.group(1), default_year=current.year)
        second = _parse_arabic_date(range_match.group(2), default_year=current.year)
        if first and second:
            return _build("custom", first, second, now=current, interpreted=True)

    # Single explicit date anywhere in the question.
    # For scheduled upcoming events (e.g., "مباراة الأهلي يوم 25 ديسمبر" or "انتخابات 2027"),
    # a future event date inside a natural question is NOT an invalid publication filter.
    _UPCOMING_EVENT_CUES = (
        "مباراه", "مباريات", "موعد", "مواعيد", "انتخابات", "بطوله",
        "موتمر", "قمه", "حفل", "امتحان", "امتحانات", "طقس",
        "القادم", "القادمه", "المقبل", "المقبله", "الجاي", "الجايه",
    )
    parsed_date = _parse_arabic_date(normalized_text, default_year=current.year)
    if parsed_date:
        if parsed_date > current.date() and any(cue in normalized_text for cue in _UPCOMING_EVENT_CUES):
            return _build("all", None, None, now=current, interpreted=False)
        return _build("specific", parsed_date, parsed_date, now=current, interpreted=True)

    # Strip newspaper names / fixed idioms containing "اليوم" before relative matching
    # so "أخبار اليوم السابع" or "المصري اليوم" does not falsely trigger last_24h.
    scrubbed_text = re.sub(
        r"(?:اليوم\s+السابع|المصري\s+اليوم|(?:جريده|صحيفه|موقع|بوابه|مؤسسه)\s+اخبار\s+اليوم|سوق\s+اليوم\s+الواحد|اليوم\s+الواحد|اليوم\s+العالمي)",
        " ",
        normalized_text,
    )

    # Natural-language relative windows. Longest phrases first.
    if re.search(r"(اخر|خلال)\s*(ال)?\s*24\s*ساع", scrubbed_text) or re.search(r"(?:^|[\s؟?،,؛;.:!])(?:اليوم|النهارده|النهاردا)(?:$|[\s؟?،,؛;.:!])", scrubbed_text):
        return _build("last_24h", None, None, now=current, interpreted=True)
    if re.search(r"(?:اول|قبل)\s+(?:امبارح|انبارح|النبارح|البارح|امس)", scrubbed_text):
        two_days_ago = current.date() - timedelta(days=2)
        return _build("specific", two_days_ago, two_days_ago, now=current, interpreted=True)
    if re.search(r"(?:^|[\s؟?،,؛;.:!])(?:امس|امبارح|انبارح|النبارح|البارح|البارحه)(?:$|[\s؟?،,؛;.:!])", scrubbed_text):
        return _build("yesterday", None, None, now=current, interpreted=True)
    if re.search(r"(اخر|خلال)\s*(ال)?\s*7\s*(ايام|يوم)", scrubbed_text) or re.search(r"(?:منذ|من|قبل)\s+اسبوع", scrubbed_text):
        return _build("last_7d", None, None, now=current, interpreted=True)
    if re.search(r"(اخر|خلال)\s*(ال)?\s*30\s*(يوما|يوم|ايام)", scrubbed_text) or re.search(r"(?:منذ|من|قبل)\s+شهر", scrubbed_text):
        return _build("last_30d", None, None, now=current, interpreted=True)
    custom_days = re.search(r"(?:اخر|خلال)\s*(?:ال)?\s*(\d{1,2})\s*(?:ايام|يوم|يوما)", scrubbed_text)
    if custom_days:
        n_days = max(1, min(90, int(custom_days.group(1))))
        start_day = current.date() - timedelta(days=n_days - 1)
        return _build("custom", start_day, current.date(), now=current, interpreted=True)
    if re.search(r"(?:اخر|خلال)\s+يومين", scrubbed_text):
        start_day = current.date() - timedelta(days=1)
        return _build("custom", start_day, current.date(), now=current, interpreted=True)
    if re.search(r"(ال)?اسبوع\s*(ال)?ماضي", scrubbed_text):
        return _build("last_week", None, None, now=current, interpreted=True)
    if re.search(r"(ال)?شهر\s*(ال)?ماضي", scrubbed_text):
        return _build("last_month", None, None, now=current, interpreted=True)
    if re.search(r"منذ\s*بدايه\s*(ال)?شهر", scrubbed_text) or "هذا الشهر" in scrubbed_text:
        return _build("this_month", None, None, now=current, interpreted=True)
    if "هذا الاسبوع" in scrubbed_text:
        return _build("this_week", None, None, now=current, interpreted=True)

    return _build("all", None, None, now=current)
