"""Regressions for answer-aligned transcript timestamps and citation sections."""
import unittest

from src.llm_analyzer import _tokenize_for_grounding
from src.rag_engine import (
    _answer_is_low_information,
    _answer_has_unsupported_numeric_claims,
    _answer_negative_claim_lacks_cited_support,
    _answer_omits_salient_evidence_numbers,
    _answer_text_for_citation,
    _cited_numeric_claims_lack_source_support,
    _clean_youtube_context_text,
    _drop_invalid_measurement_sentences,
    _question_expects_numbers,
    _select_numeric_evidence_quote,
    _select_youtube_answer_timestamp,
)

TIMED_WEATHER = [
    (
        "[0 ms] مناطق من القاهرة الكبرى تشهد نشاط رياح تتراوح سرعتها "
        "بين 30 و40 كم في الساعة على فترات متقطعة.",
        0,
        5000,
    ),
    (
        "[5000 ms] وتظهر بعض السحب على مناطق متفرقة من شمال البلاد.",
        5000,
        10000,
    ),
    (
        "[10000 ms] وتستمر فرص الأمطار الخفيفة على السواحل الشمالية.",
        10000,
        15000,
    ),
    (
        "[20000 ms] وسرعة الرياح من 50 إلى 60 كم في الساعة، وبالنسبة "
        "لدرجات الحرارة المتوقعة غدا الخميس القاهرة 2012 الإسكندرية 2014.",
        20000,
        26000,
    ),
    (
        "[26000 ms] ويستمر انخفاض الحرارة خلال فترات الليل.",
        26000,
        30000,
    ),
]

WEATHER_ANSWER = (
    "درجات الحرارة في القاهرة 20 و12، وسرعة الرياح 60 كم في الساعة."
)


class TimestampAlignmentTests(unittest.TestCase):
    def test_citation_section_selects_the_bullet_that_follows_it(self):
        answer = (
            "• <strong>[1]</strong> eXtra news: الحرارة 20 درجة. "
            "<strong>[2]</strong> شاهد اليوم: الحرارة 12 درجة."
        )
        first = _answer_text_for_citation(answer, 1)
        second = _answer_text_for_citation(answer, 2)
        self.assertIn("eXtra news", first)
        self.assertNotIn("شاهد اليوم", first)
        self.assertIn("شاهد اليوم", second)
        self.assertIn("12", second)

    def test_terminal_citation_uses_the_preceding_sentence(self):
        answer = "ارتفعت الحرارة إلى 20 درجة [1]. وتوقعت النشرة انخفاضها غدا."
        local = _answer_text_for_citation(answer, 1)
        self.assertIn("20", local)
        self.assertNotIn("انخفاضها", local)

    def test_specific_numbers_win_over_a_similar_passage(self):
        selected = _select_youtube_answer_timestamp(TIMED_WEATHER, WEATHER_ANSWER)
        self.assertIsNotNone(selected)
        start_ms, _end_ms, quote = selected
        self.assertGreaterEqual(start_ms, 20000)
        self.assertIn("60", quote)
        self.assertIn("2012", quote)

    def test_numeric_window_survives_low_word_overlap(self):
        chunks = [
            ("[0 ms] مقدمة عن حالة الطقس في القاهرة.", 0, 5000),
            ("[70000 ms] القاهرة 2012 الإسكندرية 2014.", 70000, 80000),
        ]
        selected = _select_youtube_answer_timestamp(chunks, "القاهرة 20 و12")
        self.assertIsNotNone(selected)
        self.assertEqual(selected[0], 70000)
        self.assertIn("2012", selected[2])

    def test_context_has_no_timestamp_tags(self):
        item = {
            "source_type": "youtube",
            "_timed_chunks": [
                ("[97000-103400 ms][unknown speaker] وقف حقيقي لاطلاق النار", 97000, 103400),
                ("[94000-99900 ms][unknown speaker] لا نستطيع الحديث عن ان هناك", 94000, 99900),
            ],
        }
        text = _clean_youtube_context_text(item)
        self.assertNotIn("[", text)
        self.assertLess(text.index("لا نستطيع"), text.index("وقف حقيقي"))


class LowInformationAnswerTests(unittest.TestCase):
    def test_citation_digits_do_not_make_a_refusal_informative(self):
        answer = (
            "وفقًا للفيديو [1]، فإن حالة الطقس في القاهرة ليست واضحة. "
            "لم يتم ذكر تفاصيل عن حالة الطقس."
        )
        self.assertTrue(_answer_is_low_information(answer))

    def test_answer_with_real_figures_is_not_low_information(self):
        answer = "الحرارة في القاهرة 20 درجة نهارًا و12 درجة ليلًا [1]."
        self.assertFalse(_answer_is_low_information(answer))


class NegativeCitationSupportTests(unittest.TestCase):
    def _sources(self):
        newspaper = {
            "source_type": "newspaper",
            "title": "مصر تقود جهودًا لتنفيذ اتفاق وقف إطلاق النار",
            "summary_generated": "أكد الخبير أن مصر تعمل على تنفيذ اتفاق وقف إطلاق النار.",
            "chunks": ["تنفيذ اتفاق وقف إطلاق النار في غزة."],
        }
        video = {
            "source_type": "youtube",
            "title": "عنوان وصفي",
            "summary_generated": "",
            "chunks": [
                "حتى هذه اللحظة لا نستطيع الحديث عن أن هناك وقف حقيقي لإطلاق النار."
            ],
        }
        return [newspaper, video]

    def test_negation_cited_only_to_an_asserting_source_is_rejected(self):
        answer = "لا يوجد وقف حقيقي لإطلاق النار في غزة [1]."
        self.assertTrue(
            _answer_negative_claim_lacks_cited_support(
                answer, self._sources(), ("وقف", "اطلاق", "نار")
            )
        )

    def test_negation_cited_to_the_negating_transcript_is_accepted(self):
        answer = "لا يوجد وقف حقيقي لإطلاق النار في غزة [2]."
        self.assertFalse(
            _answer_negative_claim_lacks_cited_support(
                answer, self._sources(), ("وقف", "اطلاق", "نار")
            )
        )


class ArabicPunctuationTokenizationTests(unittest.TestCase):
    def test_arabic_punctuation_does_not_stick_to_words(self):
        tokens = _tokenize_for_grounding("حريق الوراق، في 29 نوفمبر 2026؟")
        self.assertIn("الوراق", tokens)
        self.assertIn("نوفمبر", tokens)
        self.assertNotIn("الوراق،", tokens)


class MeasurementUnitGuardTests(unittest.TestCase):
    def test_length_unit_on_wind_speed_is_removed(self):
        answer = (
            "• <strong>[1]</strong> الحرارة 20 درجة. "
            "تنشط الرياح وتكون بسرعة تتراوح بين 2 إلى 4 أمتار. "
            "فرص الأمطار خفيفة."
        )
        cleaned = _drop_invalid_measurement_sentences(answer)
        self.assertIn("الحرارة 20", cleaned)
        self.assertNotIn("أمتار", cleaned)
        self.assertIn("فرص الأمطار", cleaned)

    def test_valid_speed_unit_is_kept(self):
        answer = "سرعة الرياح من 50 إلى 60 كم في الساعة."
        cleaned = _drop_invalid_measurement_sentences(answer)
        self.assertIn("50", cleaned)
        self.assertIn("الساعة", cleaned)

    def test_wave_height_without_speed_is_kept(self):
        answer = "ارتفاع الأمواج من مترين إلى 4 أمتار."
        cleaned = _drop_invalid_measurement_sentences(answer)
        self.assertIn("الأمواج", cleaned)


class NumericEvidenceGuardTests(unittest.TestCase):
    def _weather_item(self):
        return {
            "source_type": "youtube",
            "source_id": "weather-1",
            "_timed_chunks": [
                ("[0 ms] نتحدث عن فرص الأمطار في القاهرة الكبرى.", 0, 5000),
                (
                    "[5000 ms] عظمى في القاهرة الكبرى فتره النهار 20 ل 21 درجه مئويه.",
                    5000,
                    10000,
                ),
                (
                    "[10000 ms] الصغرى فتره الليل 12 ل 13 درجه مئويه.",
                    10000,
                    15000,
                ),
            ],
        }

    def test_weather_question_expects_numbers(self):
        self.assertTrue(_question_expects_numbers("ما حالة الطقس في القاهرة اليوم؟"))

    def test_weather_forecast_question_does_not_expect_numbers(self):
        # "طقس" alone must not open the numeric-evidence guard for a forecast
        # question that asks for expected conditions, not measurements.
        self.assertFalse(_question_expects_numbers("ما توقعات الطقس في مصر اليوم؟"))
        self.assertFalse(_question_expects_numbers("ما توقع الطقس في مصر اليوم؟"))
        # A temperature-state question still expects the measured figures.
        self.assertTrue(_question_expects_numbers("ما درجات حرارة الطقس في مصر اليوم؟"))

    def test_vague_weather_answer_is_rejected(self):
        answer = "توقعت هيئة الأرصاد طقسًا معتدلًا مع ارتفاع الحرارة ليلًا."
        self.assertTrue(
            _answer_omits_salient_evidence_numbers(
                answer, "ما حالة الطقس في القاهرة اليوم؟", [self._weather_item()]
            )
        )

    def test_answer_with_only_the_daytime_high_is_rejected(self):
        answer = "العظمى في القاهرة 20 درجة نهارًا."
        self.assertTrue(
            _answer_omits_salient_evidence_numbers(
                answer, "ما حالة الطقس في القاهرة اليوم؟", [self._weather_item()]
            )
        )

    def test_answer_with_the_temperatures_is_accepted(self):
        answer = "العظمى في القاهرة 20 درجة نهارًا والصغرى 12 درجة ليلًا."
        self.assertFalse(
            _answer_omits_salient_evidence_numbers(
                answer, "ما حالة الطقس في القاهرة اليوم؟", [self._weather_item()]
            )
        )

    def test_answer_with_a_figure_absent_from_evidence_is_rejected(self):
        answer = "العظمى في القاهرة 20 إلى 24 درجة نهارًا والصغرى 12 درجة ليلًا."
        self.assertTrue(
            _answer_has_unsupported_numeric_claims(
                answer, "ما حالة الطقس في القاهرة اليوم؟", [self._weather_item()]
            )
        )

    def test_answer_with_only_evidence_figures_is_accepted(self):
        answer = "العظمى في القاهرة 20 إلى 21 درجة نهارًا والصغرى 12 إلى 13 ليلًا."
        self.assertFalse(
            _answer_has_unsupported_numeric_claims(
                answer, "ما حالة الطقس في القاهرة اليوم؟", [self._weather_item()]
            )
        )

    def test_numeric_quote_contains_both_temperature_ranges(self):
        quote, _start_ms, _end_ms = _select_numeric_evidence_quote(
            self._weather_item(), {"طقس", "قاهره"}
        )
        self.assertIn("20", quote)
        self.assertIn("12", quote)

    def _collapsed_table_item(self):
        return {
            "source_type": "youtube",
            "source_id": "weather-2",
            "_timed_chunks": [
                (
                    "[70000 ms] وبالنسبة لدرجات الحرارة المتوقعة غدا الخميس "
                    "القاهرة 2012 الإسكندرية 2014.",
                    70000,
                    80000,
                ),
            ],
        }

    def test_day_night_ranges_attributed_to_a_table_source_are_rejected(self):
        answer = (
            "• [1] eXtra news: العظمى في القاهرة 20 ل 21 والصغرى 12 ل 13. "
            "• [2] شاهد اليوم: العظمى في القاهرة 20 ل 21 والصغرى 12 ل 13 "
            "مع استمرار الأجواء الشتوية المعتدلة خلال فترات النهار والليل."
        )
        self.assertTrue(
            _cited_numeric_claims_lack_source_support(
                answer,
                "ما حالة الطقس في القاهرة اليوم؟",
                [self._weather_item(), self._collapsed_table_item()],
            )
        )

    def test_collapsed_table_values_attributed_to_the_table_source_are_accepted(self):
        answer = (
            "• [1] eXtra news: العظمى في القاهرة 20 ل 21 والصغرى 12 ل 13. "
            "• [2] شاهد اليوم: القاهرة 20 و12 والإسكندرية 20 و14 "
            "مع استمرار الأجواء الشتوية المعتدلة خلال فترات النهار والليل."
        )
        self.assertFalse(
            _cited_numeric_claims_lack_source_support(
                answer,
                "ما حالة الطقس في القاهرة اليوم؟",
                [self._weather_item(), self._collapsed_table_item()],
            )
        )


if __name__ == "__main__":
    unittest.main()
