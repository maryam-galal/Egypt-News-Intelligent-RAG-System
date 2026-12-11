import unittest

from src.query_router import route_query_fast_path
from src.arabic_query import understand_query


class IntentClassifierRegressionTests(unittest.TestCase):
    def test_greeting_routes_to_chitchat(self):
        routed = route_query_fast_path("إزيك")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.intent, "chitchat")

    def test_greeting_with_bot_name_routes_to_chitchat(self):
        routed = route_query_fast_path("السلام عليكم يا شات بوت")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.intent, "chitchat")

    def test_out_of_domain_programming_request(self):
        # The real router treats this as a general query unless fast-path catches it;
        # the important guard is that it is not a latest-news request and not incomplete.
        understood = understand_query("اكتب لي كود بايثون لحساب الأعداد الأولية")
        self.assertEqual(understood.intent, "specific_news")

    def test_out_of_domain_general_knowledge(self):
        understood = understand_query("ما عاصمة فرنسا")
        self.assertEqual(understood.intent, "specific_news")

    def test_latest_news_question_is_not_ambiguous(self):
        understood = understand_query("إيه الأخبار؟")
        self.assertEqual(understood.intent, "latest_news")
        routed = route_query_fast_path("إيه الأخبار؟")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.intent, "latest_news")

    def test_specific_news_question_remains_news_query(self):
        understood = understand_query("ما آخر المستجدات المتعلقة بـالمستشفيات في القاهرة خلال اليوم؟")
        self.assertEqual(understood.intent, "specific_news")

    def test_comparison_question_is_not_ambiguous(self):
        understood = understand_query("قارن ما نُشر عن المستشفيات في القاهرة وما نُشر في البحيرة.")
        self.assertEqual(understood.intent, "specific_news")


if __name__ == "__main__":
    unittest.main()

