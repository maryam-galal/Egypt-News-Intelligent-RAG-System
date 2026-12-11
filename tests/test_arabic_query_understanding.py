import unittest

from src.arabic_query import (
    FORMAL_INVALID_REPLY,
    classify_incomplete_query,
    classify_news_domain,
    is_broad_domain_request,
    is_event_description_question,
    is_gold_price_question,
    is_hard_invalid_input,
    is_latest_news_request,
    understand_query,
)
from src.rag_evidence_assessment import assess_evidence


class ArabicDomainClassificationTests(unittest.TestCase):
    def test_broad_domain_questions_are_classified_by_requested_domain(self):
        cases = {
            "احوال مصر السياسيه": "politics",
            "أوضاع مصر الاقتصادية": "economy",
            "مستجدات مصر الاجتماعيه": "society",
            "اخبار مصر الرياضيه": "sports",
            "ماذا عن الاقتصاديه": "economy",
            "وماذا عن السياسة؟": "politics",
            "طب اجتماعياً؟": "society",
            "والرياضة؟": "sports",
            "عايزة نفس الملخص بس عن الاقتصاد.": "economy",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(classify_news_domain(query), expected)
                self.assertTrue(is_broad_domain_request(query))

    def test_specific_subject_question_is_not_a_broad_domain_overview(self):
        cases = [
            "ما هى اسعار الدهب اليوم",
            "سعر الذهب عيار 21 اليوم",
            "مباراة الأهلي اليوم",
            "مواعيد المونوريل",
        ]
        for query in cases:
            with self.subTest(query=query):
                self.assertFalse(is_broad_domain_request(query))

    def test_gold_price_question_detection_requires_gold_and_price(self):
        for query in (
            "ما هى اسعار الدهب اليوم",
            "سعر الذهب عيار 21 بكام النهارده؟",
            "بكام الدهب النهارده؟",
        ):
            with self.subTest(query=query):
                self.assertTrue(is_gold_price_question(query))
        for query in ("تاريخ الذهب في مصر", "أخبار الذهب", "سعر الدولار اليوم"):
            with self.subTest(query=query):
                self.assertFalse(is_gold_price_question(query))


class ArabicQueryUnderstandingTests(unittest.TestCase):
    def test_generic_latest_news_variations_are_recognized(self):
        cases = [
            "آخر الأخبار",
            "ما هي آخر الأخبار؟",
            "أحدث الأخبار",
            "ما الجديد؟",
            "آخر التطورات",
            "مستجدات الأحداث",
            "أهم الأخبار اليوم",
            "ملخص الأخبار",
            "إيه الأخبار؟",
        ]
        for query in cases:
            with self.subTest(query=query):
                self.assertTrue(is_latest_news_request(query))
                understood = understand_query(query)
                self.assertEqual(understood.intent, "latest_news")
                self.assertFalse(is_hard_invalid_input(query))

    def test_event_description_questions_are_not_latest_news(self):
        cases = [
            "ما الذي حدث في الإسكندرية بسبب الأمطار الغزيرة؟",
            "ماذا حدث في الوراق؟",
            "ما جرى في العطارين؟",
        ]
        for query in cases:
            with self.subTest(query=query):
                self.assertTrue(is_event_description_question(query))
                self.assertFalse(is_latest_news_request(query))
        self.assertFalse(is_event_description_question("آخر الأخبار"))
        self.assertFalse(is_event_description_question("مشروع النهر"))

    def test_topic_specific_latest_news_is_not_incomplete(self):
        cases = ["آخر أخبار غزة", "أحدث أخبار الاقتصاد", "آخر تطورات المونوريل"]
        for query in cases:
            with self.subTest(query=query):
                self.assertFalse(is_latest_news_request(query))
                understood = understand_query(query)
                self.assertNotIn(understood.intent, {"invalid_question", "ambiguous_clarification"})
                self.assertFalse(is_hard_invalid_input(query))

    def test_incomplete_or_invalid_inputs_are_rejected(self):
        cases = [
            "محتاج4",
            "محتاج",
            "محتاج 4",
            "آخر",
            "أحدث",
            "ما",
            "ليه",
            "إيه",
            "الأخبار؟",
            "asdfgh",
            "12345",
            "!!!",
            "",
        ]
        for query in cases:
            with self.subTest(query=query):
                understood = understand_query(query)
                self.assertIn(understood.intent, {"invalid_question", "ambiguous_clarification"})
                intent, _reason = classify_incomplete_query(query)
                self.assertIn(intent, {"invalid_question", "ambiguous_clarification"})

    def test_valid_short_questions_are_not_rejected(self):
        cases = ["من الرئيس؟", "متى بدأت الحرب؟", "مواعيد المونوريل"]
        for query in cases:
            with self.subTest(query=query):
                understood = understand_query(query)
                self.assertEqual(understood.intent, "specific_news")
                self.assertFalse(is_hard_invalid_input(query))

    def test_relation_aware_evidence_rejects_same_word_different_subject(self):
        question = "مواعيد المونوريل"
        irrelevant = {
            "article_id": 1,
            "title": "مواعيد قطارات الإسكندرية اليوم",
            "summary_generated": "تعرف على مواعيد قطارات الإسكندرية والمترو الساحلي اليوم.",
            "chunks": ["مواعيد قطارات الإسكندرية تبدأ من السادسة صباحا."],
            "source_type": "newspaper",
        }
        relevant = {
            "article_id": 2,
            "title": "مواعيد المونوريل",
            "summary_generated": "مواعيد تشغيل المونوريل في القاهرة الجديدة.",
            "chunks": ["تبدأ مواعيد تشغيل المونوريل من السابعة صباحا حتى العاشرة مساء."],
            "source_type": "newspaper",
        }
        assessment = assess_evidence(question, [irrelevant])
        self.assertFalse(assessment.sufficient)
        self.assertNotIn(1, [item.get("article_id") for item in assessment.usable_items])

        assessment = assess_evidence(question, [irrelevant, relevant])
        self.assertTrue(assessment.sufficient)
        self.assertEqual([item.get("article_id") for item in assessment.usable_items], [2])

    def test_formal_invalid_reply_constant(self):
        self.assertEqual(
            FORMAL_INVALID_REPLY,
            "يرجى إدخال سؤال واضح ومكتمل حتى أتمكن من مساعدتك.",
        )


if __name__ == "__main__":
    unittest.main()
