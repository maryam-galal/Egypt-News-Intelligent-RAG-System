"""Read-only validation and quality reporting for local YouTube transcripts.

The validator never rewrites the source file. It normalizes text only in the
parsed representation, preserves every supplied offset, and never invents an
end timestamp. Validation is independent of usage authorization: a transcript
can be technically valid while remaining pending a rights review.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.transcript_ingestion import TranscriptSegment, normalize_transcript_text, parse_transcript_file

SUPPORTED_SUFFIXES = frozenset({".txt", ".srt", ".vtt"})
ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
LATIN_RE = re.compile(r"[A-Za-z]")
DIGIT_RE = re.compile(r"[0-9]")


@dataclass(frozen=True, slots=True)
class TranscriptQualityReport:
    video_id: str
    path: str
    exists: bool
    byte_size: int
    sha256: str
    encoding: str
    bom_present: bool
    newline_style: str
    provenance: str
    language: str
    valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    segment_count: int = 0
    ordered: bool = False
    start_offsets_ms: tuple[int | None, ...] = ()
    end_offsets_present: bool = False
    missing_end_timestamps: int = 0
    timestamps_available: bool = False
    duration_represented_ms: int | None = None
    duration_note: str = ""
    duplicate_segment_count: int = 0
    duplicate_sequences: tuple[int, ...] = ()
    empty_segment_count: int = 0
    arabic_character_count: int = 0
    latin_character_count: int = 0
    digit_count: int = 0
    uncertain_terms: tuple[dict[str, Any], ...] = ()
    text_preview: str = ""
    segments: tuple[dict[str, Any], ...] = field(default_factory=tuple, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "path": self.path,
            "exists": self.exists,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "encoding": self.encoding,
            "bom_present": self.bom_present,
            "newline_style": self.newline_style,
            "provenance": self.provenance,
            "language": self.language,
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "segment_count": self.segment_count,
            "ordered": self.ordered,
            "start_offsets_ms": list(self.start_offsets_ms),
            "end_offsets_present": self.end_offsets_present,
            "missing_end_timestamps": self.missing_end_timestamps,
            "timestamps_available": self.timestamps_available,
            "duration_represented_ms": self.duration_represented_ms,
            "duration_note": self.duration_note,
            "duplicate_segment_count": self.duplicate_segment_count,
            "duplicate_sequences": list(self.duplicate_sequences),
            "empty_segment_count": self.empty_segment_count,
            "arabic_character_count": self.arabic_character_count,
            "latin_character_count": self.latin_character_count,
            "digit_count": self.digit_count,
            "uncertain_terms": list(self.uncertain_terms),
            "text_preview": self.text_preview,
        }


def _newline_style(raw: bytes) -> str:
    crlf = raw.count(b"\r\n")
    lf = raw.count(b"\n") - crlf
    cr = raw.count(b"\r") - crlf
    styles = [name for name, count in (("CRLF", crlf), ("LF", lf), ("CR", cr)) if count]
    return "mixed" if len(styles) > 1 else (styles[0] if styles else "none")


def _segment_dict(segment: TranscriptSegment) -> dict[str, Any]:
    return {
        "sequence": segment.sequence,
        "start_ms": segment.start_ms,
        "end_ms": segment.end_ms,
        "text": segment.text,
        "speaker_label": segment.speaker_label,
        "discourse_role": segment.discourse_role.value,
    }


def validate_transcript_file(
    path: str | Path,
    *,
    video_id: str = "",
    provenance: str = "public_youtube_transcript_ui",
    language: str = "ar",
    uncertain_terms: Iterable[str] = (),
) -> TranscriptQualityReport:
    """Validate one local transcript without writing to it or any database."""
    source_path = Path(path)
    if not source_path.is_file():
        return TranscriptQualityReport(
            video_id=video_id,
            path=str(source_path),
            exists=False,
            byte_size=0,
            sha256="",
            encoding="unknown",
            bom_present=False,
            newline_style="none",
            provenance=provenance,
            language=language,
            valid=False,
            errors=("transcript_file_not_found",),
        )

    raw = source_path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    errors: list[str] = []
    warnings: list[str] = []
    try:
        text = raw.decode("utf-8-sig")
        encoding = "UTF-8"
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        encoding = "UTF-8 (replacement characters present)"
        errors.append("invalid_utf8")

    if source_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        errors.append("unsupported_transcript_format")
    digest = hashlib.sha256(raw).hexdigest()

    try:
        segments = list(parse_transcript_file(source_path))
    except (ValueError, OSError) as exc:
        return TranscriptQualityReport(
            video_id=video_id,
            path=str(source_path),
            exists=True,
            byte_size=len(raw),
            sha256=digest,
            encoding=encoding,
            bom_present=bom,
            newline_style=_newline_style(raw),
            provenance=provenance,
            language=language,
            valid=False,
            errors=tuple(errors + [f"parse_error: {exc}"]),
            warnings=tuple(warnings),
        )

    if not segments:
        errors.append("no_segments")

    start_offsets = tuple(segment.start_ms for segment in segments)
    any_timed = any(segment.start_ms is not None for segment in segments)
    if any_timed:
        ordered = all(
            current.start_ms is not None
            and previous.start_ms is not None
            and current.start_ms >= previous.start_ms
            for previous, current in zip(segments, segments[1:])
        )
        if not ordered:
            errors.append("segments_not_ordered")
    else:
        ordered = True

    missing_end = sum(1 for segment in segments if segment.end_ms is None)
    end_present = missing_end == 0 and bool(segments)
    timestamps_available = bool(segments) and all(segment.start_ms is not None for segment in segments)

    normalized = [normalize_transcript_text(segment.text) for segment in segments]
    duplicate_sequences: list[int] = []
    seen: dict[str, int] = {}
    for segment, value in zip(segments, normalized):
        if not value:
            errors.append(f"empty_segment:{segment.sequence}")
            continue
        key = unicodedata.normalize("NFKC", value)
        if key in seen:
            duplicate_sequences.append(segment.sequence)
        else:
            seen[key] = segment.sequence

    joined = " ".join(normalized)
    arabic_count = len(ARABIC_RE.findall(joined))
    latin_count = len(LATIN_RE.findall(joined))
    digit_count = len(DIGIT_RE.findall(joined))
    if arabic_count == 0:
        errors.append("no_arabic_text")
    if latin_count and latin_count > arabic_count:
        warnings.append("latin_text_dominates")
    if not timestamps_available:
        warnings.append("no_start_timestamps")
    if missing_end:
        warnings.append("end_timestamps_unavailable_not_invented")

    uncertain_report: list[dict[str, Any]] = []
    for term in uncertain_terms:
        needle = normalize_transcript_text(term)
        if not needle:
            continue
        occurrences = joined.count(needle)
        uncertain_report.append({
            "term": term,
            "preserved": occurrences > 0,
            "occurrences": occurrences,
        })
        if occurrences == 0:
            warnings.append(f"uncertain_term_not_found:{term}")

    represented = None
    duration_note = "No timestamps were supplied; duration is unknown."
    known = [value for value in start_offsets if value is not None]
    if known:
        represented = max(known) - min(known)
        duration_note = (
            "Duration is the span between the first and last supplied start offsets. "
            "It is not a measured audio duration, and no end timestamp was inferred."
        )

    valid = not errors
    return TranscriptQualityReport(
        video_id=video_id,
        path=str(source_path),
        exists=True,
        byte_size=len(raw),
        sha256=digest,
        encoding=encoding,
        bom_present=bom,
        newline_style=_newline_style(raw),
        provenance=provenance,
        language=language,
        valid=valid,
        errors=tuple(errors),
        warnings=tuple(warnings),
        segment_count=len(segments),
        ordered=ordered,
        start_offsets_ms=start_offsets,
        end_offsets_present=end_present,
        missing_end_timestamps=missing_end,
        timestamps_available=timestamps_available,
        duration_represented_ms=represented,
        duration_note=duration_note,
        duplicate_segment_count=len(duplicate_sequences),
        duplicate_sequences=tuple(duplicate_sequences),
        empty_segment_count=sum(1 for value in normalized if not value),
        arabic_character_count=arabic_count,
        latin_character_count=latin_count,
        digit_count=digit_count,
        uncertain_terms=tuple(uncertain_report),
        text_preview=joined[:280],
        segments=tuple(_segment_dict(segment) for segment in segments),
    )


def report_markdown(report: Mapping[str, Any]) -> str:
    """Render a stable, human-readable quality report."""
    lines = [
        f"# Transcript quality report — {report.get('video_id') or Path(str(report.get('path'))).stem}",
        "",
        f"- Valid: **{bool(report.get('valid'))}**",
        f"- Encoding: {report.get('encoding')} (BOM: {bool(report.get('bom_present'))})",
        f"- SHA-256: `{report.get('sha256')}`",
        f"- Provenance: `{report.get('provenance')}`",
        f"- Language: `{report.get('language')}`",
        f"- Segments: {report.get('segment_count')}",
        f"- Ordered: {bool(report.get('ordered'))}",
        f"- Start offsets (ms): {report.get('start_offsets_ms')}",
        f"- End timestamps present: {bool(report.get('end_offsets_present'))}",
        f"- Missing end timestamps: {report.get('missing_end_timestamps')} (not invented)",
        f"- Duration represented by supplied timestamps: {report.get('duration_represented_ms')} ms",
        f"- Duplicate segments: {report.get('duplicate_segment_count')}",
        f"- Empty segments: {report.get('empty_segment_count')}",
        f"- Arabic / Latin characters: {report.get('arabic_character_count')} / {report.get('latin_character_count')}",
        "",
        "## Validation errors",
        "",
    ]
    errors = report.get("errors") or []
    lines.extend([f"- {error}" for error in errors] or ["- None"])
    lines.extend(["", "## Warnings", ""])
    warnings = report.get("warnings") or []
    lines.extend([f"- {warning}" for warning in warnings] or ["- None"])
    lines.extend(["", "## Uncertain terms (preserved exactly)", ""])
    terms = report.get("uncertain_terms") or []
    lines.extend(
        [f"- `{item.get('term')}`: {item.get('occurrences')} occurrence(s), preserved={bool(item.get('preserved'))}" for item in terms]
        or ["- None supplied"]
    )
    lines.extend([
        "",
        "## Duration note",
        "",
        str(report.get("duration_note") or ""),
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Generalized Transcript Excerpt Quality Validation (ASR corruption & fragments)
# ---------------------------------------------------------------------------

_ALLOWED_NUMBER_SUFFIX_UNITS = frozenset({
    "م", "ج", "كم", "سم", "مم", "جم", "مل", "كجم", "ه", "هـ", "س", "د", "ث",
})
_ASR_DIGIT_ARABIC_FUSION_RE = re.compile(r"(?<!\w)(\d+)([\u0621-\u064A]{2,})")
_ASR_ARABIC_DIGIT_FUSION_RE = re.compile(r"(?<!\w)([\u0621-\u064A]{2,})(\d+)(?!\w)")
_MIXED_ARABIC_LATIN_TOKEN_RE = re.compile(r"(?:[\u0621-\u064A][A-Za-z]|[A-Za-z][\u0621-\u064A])")

_INCOMPLETE_LEADING_WORDS = frozenset({
    "ان", "أن", "إن", "بان", "بأن", "لان", "لأن", "التي", "الذي", "الذين",
    "والتي", "والذي", "حيث", "مما", "لكن", "ولكن", "بل", "او", "أو",
    "ليصل", "لتصل", "لذلك", "بالتالي", "كذلك", "ايضا", "أيضا", "القادم", "الماضي",
})

_REPORTING_OR_ACTION_LEAD_VERBS = frozenset({
    "اكد", "اكدت", "يؤكد", "تؤكد", "اعلن", "اعلنت", "يعلن", "تعلن",
    "اشار", "اشارت", "يشير", "تشير", "قال", "قالت", "يقول", "تقول",
    "اوضح", "اوضحت", "يوضح", "توضح", "كشف", "كشفت", "يكشف", "تكشف",
    "ذكر", "ذكرت", "يذكر", "تذكر", "افاد", "افادت", "يفيد", "تفيد",
    "صرح", "صرحت", "يصرح", "تصرح", "وافق", "وافقت", "قرر", "قررت",
    "وجه", "وجهت", "شدد", "شددت", "بحث", "بحثت", "شهد", "شهدت",
    "استعرض", "استعرضت", "وقع", "وقعت", "اندلع", "اندلعت", "اصدر", "اصدرت",
    "اتخذ", "اتخذت", "نفذ", "نفذت", "سجل", "سجلت", "ارتفع", "ارتفعت",
    "انخفض", "انخفضت", "تراجع", "تراجعت", "استقر", "استقرت", "بدات", "بدا",
})

_INCOMPLETE_TRAILING_WORDS = frozenset({
    # Prepositions, conjunctions, subordinating particles
    "من", "في", "فى", "علي", "على", "الي", "إلى", "عن", "مع", "بين",
    "حتي", "حتى", "منذ", "خلال", "عبر", "نحو", "ضد", "تجاه", "حول",
    "بشان", "بشأن", "وفق", "طبقا", "حسب", "بسبب", "بواسطة", "بمناسبه", "بمناسبة",
    "بعد", "قبل", "تحت", "فوق", "امام", "أمام", "داخل", "خارج", "ظل", "اطار", "إطار",
    "و", "او", "أو", "ثم", "بل", "لكن", "ولكن", "ان", "أن", "إن", "بان", "بأن",
    "لان", "لأن", "التي", "الذي", "الذين", "والتي", "والذي", "حيث", "كما", "مما",
    "اذ", "إذ", "لو", "اذا", "إذا", "انها", "انه", "انهم",
    # Transitive verbs & verbal nouns that require an object/complement
    "تتضمن", "يتضمن", "تشمل", "يشمل", "تستهدف", "يستهدف", "تؤكد", "يؤكد",
    "اكد", "اكدت", "اعلن", "اعلنت", "اشار", "اشارت", "قال", "قالت",
    "اوضح", "اوضحت", "ليصل", "لتصل", "لتحقيق", "لتوفير", "لتنفيذ", "لتطوير",
    "صرف", "تقديم", "تنفيذ", "توفير", "انشاء", "إقامة", "اقامه", "رفع", "خفض",
    "تخصيص", "توزيع", "فتح", "اغلاق", "وقف", "بدء", "استمرار", "مواصله", "اتخاذ",
    "اجراء", "حصول", "وجود", "تحديد", "تنظيم", "تعديل", "زيادة", "زياده",
})

# Indefinite Arabic construct-head nouns (إضافة) that cannot normally terminate a
# standalone news sentence without their genitive complement (e.g. "مطابخ صندوق.").
_INCOMPLETE_INDEFINITE_CONSTRUCT_HEADS = frozenset({
    "صندوق", "وزاره", "مجلس", "هيئه", "شركه", "بنك", "لجنه", "محافظه",
    "مديريه", "مبادره", "مشروع", "برنامج", "مطابخ", "مقر", "وزير",
    "رئيس", "محافظ", "مدير", "مكتب", "قطاع", "اداره", "جهاز", "مؤسسه",
})


def _fold_excerpt_word(word: str) -> str:
    cleaned = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", word or "")
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ئ", "ي")
        .replace("ؤ", "و")
    )
    return cleaned.strip("؟?،,؛;.:!«»\"'()[]{}").lower()


def transcript_excerpt_quality_issue(
    text: str,
    *,
    min_words: int = 5,
    require_complete_clause: bool = True,
) -> str | None:
    """Detect ASR corruption, incomplete leading/trailing fragments, or low-quality excerpts.

    Returns a short diagnostic reason string when the excerpt is unsafe to present
    as standalone evidence, or ``None`` when the excerpt is coherent and usable.
    Never invents or rewrites numbers, names, or missing words.
    """
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return "empty_excerpt"

    # 1. Corrupted ASR digit-letter fusions (e.g. "4نص", "3ونص", "2الاف") without inventing fixes.
    for match in _ASR_DIGIT_ARABIC_FUSION_RE.finditer(raw):
        suffix = _fold_excerpt_word(match.group(2))
        if suffix not in _ALLOWED_NUMBER_SUFFIX_UNITS:
            return f"corrupted_asr_number_fusion:{match.group(0)}"
    for match in _ASR_ARABIC_DIGIT_FUSION_RE.finditer(raw):
        prefix = _fold_excerpt_word(match.group(1))
        if prefix not in {"عيار", "سلم", "رقم", "فصل", "بند", "ماده"}:
            return f"corrupted_asr_number_fusion:{match.group(0)}"
    if _MIXED_ARABIC_LATIN_TOKEN_RE.search(raw):
        return "corrupted_mixed_script_token"

    raw_words = [w for w in raw.split(" ") if w.strip("؟?،,؛;.:!«»\"'()[]{}")]
    if len(raw_words) < min_words:
        return "too_short_fragment"

    folded_words = [_fold_excerpt_word(w) for w in raw_words]
    folded_words = [w for w in folded_words if w]
    if len(folded_words) < min_words:
        return "too_short_fragment"

    # Excessively repetitive excerpt (ASR stutter/loop)
    unique_ratio = len(set(folded_words)) / len(folded_words)
    if len(folded_words) >= 12 and unique_ratio < 0.38:
        return "repetitive_excerpt"

    if not require_complete_clause:
        return None

    first = folded_words[0]
    last = folded_words[-1]
    stripped_first = re.sub(r"^و", "", first)

    # 2. Mid-clause leading fragment
    if first in _INCOMPLETE_LEADING_WORDS:
        return f"incomplete_leading_word:{first}"
    # Missing leading reporting verb before "ان" (e.g. "مجلس الوزراء ان الحكومه تعمل...")
    if len(folded_words) >= 4:
        for idx in (1, 2):
            if folded_words[idx] in {"ان", "بان"}:
                prefix_slice = folded_words[:idx]
                has_verb = any(
                    w in _REPORTING_OR_ACTION_LEAD_VERBS
                    or re.sub(r"^و", "", w) in _REPORTING_OR_ACTION_LEAD_VERBS
                    for w in prefix_slice
                )
                if not has_verb:
                    return "incomplete_leading_clause_missing_verb"

    # 3. Cut-off trailing fragment
    if last in _INCOMPLETE_TRAILING_WORDS:
        return f"truncated_trailing_word:{last}"
    if last in _INCOMPLETE_INDEFINITE_CONSTRUCT_HEADS and not raw_words[-1].startswith(("ال", "وال", "بال", "لل")):
        return f"truncated_construct_ending:{last}"
    # Trailing two-word incomplete phrase (e.g. "في ظل", "من خلال", "تتضمن صرف")
    if len(folded_words) >= 2:
        prev = folded_words[-2]
        if prev in {"تتضمن", "يتضمن", "تشمل", "يشمل", "في", "من", "الي", "علي", "عبر", "خلال"} and last in {
            "صرف", "ظل", "اطار", "خلال", "ضوء", "حال", "حاله", "نطاق", "حدود",
        }:
            return f"truncated_trailing_phrase:{prev}_{last}"

    return None
