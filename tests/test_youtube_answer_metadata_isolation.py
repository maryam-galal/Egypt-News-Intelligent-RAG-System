"""Regression tests: YouTube metadata must never become answer evidence.

Video titles and descriptions are discovery metadata. They may rank candidates
and label sources in the UI, but they must never enter the answer context,
supporting quotes, role-grounded excerpts, or deterministic stats examples.
"""
import json
import unittest
from io import BytesIO
from unittest.mock import patch

from src.query_router import RoutedQuery
from src.rag_engine import (
    _GLOBAL_RAG_CACHE,
    _build_deterministic_stats_answer_html,
    _build_role_grounded_answer,
    _extract_verbatim_supporting_quote,
    answer_question_with_rag,
)

TITLE = "عنوان فيديو وصفي لا يجب أن يظهر"
SUMMARY = "ملخص وصفي لا يجب أن يظهر"
TRANSCRIPT = (
    "قال القائم بأعمال سفارة فلسطين بالقاهرة إنه لا يوجد وقف حقيقي "
    "لإطلاق النار في قطاع غزة."
)
CHUNK = f"[1000-4000 ms][statement][unknown speaker] {TRANSCRIPT}"
QUESTION = "ما موقف سفارة فلسطين بالقاهرة من وقف إطلاق النار في غزة؟"


def youtube_item() -> dict:
    return {
        "article_id": 901,
        "source_type": "youtube",
        "source_id": "AZ35RgiBq7Y",
        "title": TITLE,
        "summary_generated": SUMMARY,
        "source_name": "eXtra news",
        "category": "يوتيوب",
        "governorate": None,
        "published_at": "2026-11-29T10:08:26+00:00",
        "canonical_url": "https://www.youtube.com/watch?v=AZ35RgiBq7Y",
        "chunks": [CHUNK],
        "score": 1.0,
        "_timed_chunks": [(CHUNK, 1000, 4000)],
    }


def newspaper_item() -> dict:
    return {
        "article_id": 902,
        "source_type": "newspaper",
        "source_id": None,
        "title": "خبر صحفي حقيقي عن السفارة",
        "summary_generated": "ملخص صحفي حقيقي.",
        "source_name": "صحيفة الاختبار",
        "category": "سياسة",
        "governorate": "القاهرة",
        "published_at": "2026-11-29T10:08:26+00:00",
        "canonical_url": "https://example.invalid/news/902",
        "chunks": [
            "قالت السفارة إن سفارة فلسطين بالقاهرة علقت على وقف إطلاق النار."
        ],
        "score": 1.0,
    }


class MockResponse(BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class FakeCursor:
    def execute(self, *_args, **_kwargs):
        return None

    def fetchone(self):
        return {"total_articles": 2}

    def fetchall(self):
        return [{"category": "سياسة", "cnt": 2}]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


class FakeConnection:
    def cursor(self):
        return FakeCursor()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


class YoutubeMetadataIsolationTests(unittest.TestCase):
    def setUp(self):
        _GLOBAL_RAG_CACHE.clear()

    def tearDown(self):
        _GLOBAL_RAG_CACHE.clear()

    def test_supporting_quote_uses_transcript_not_video_metadata(self):
        quote = _extract_verbatim_supporting_quote(youtube_item(), set())
        self.assertNotIn(TITLE, quote)
        self.assertNotIn(SUMMARY, quote)
        self.assertIn("سفارة فلسطين", quote)

    def test_role_grounded_answer_does_not_fall_back_to_video_title(self):
        item = youtube_item()
        item["title"] = "المتهم في حادث المصنع"
        item["summary_generated"] = "المتهم في حادث المصنع اعترف."
        answer = _build_role_grounded_answer("من المتهم في حادث المصنع؟", [item], 1)
        self.assertIsNotNone(answer)
        self.assertNotIn("المتهم في حادث المصنع", answer)
        self.assertIn("لا يحدد النص", answer)

    def test_general_top_news_bullet_uses_transcript_not_title(self):
        item = youtube_item()
        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=QUESTION),
        ), patch(
            "src.rag_engine.hybrid_retrieve", return_value=[item],
        ), patch(
            "src.rag_engine._youtube_archive_window_note", return_value="",
        ), patch(
            "src.rag_engine._youtube_source_ids_still_eligible", return_value=True,
        ):
            result = answer_question_with_rag(
                QUESTION, source_types=("youtube",), top_k=1
            )
        self.assertIn("سفارة فلسطين", result["answer"])
        self.assertNotIn(TITLE, result["answer"])
        self.assertNotIn(SUMMARY, result["answer"])
        self.assertNotIn(TITLE, result["sources"][0]["supporting_quote"])

    def test_answer_prompt_excludes_video_title_and_description(self):
        item = youtube_item()
        prompts = []

        def mock_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode("utf-8"))
            prompts.append(payload["messages"][1]["content"])
            answer = {
                "choices": [{
                    "message": {
                        "content": (
                            "قال القائم بأعمال سفارة فلسطين بالقاهرة إنه لا يوجد "
                            "وقف حقيقي لإطلاق النار في غزة [1]."
                        )
                    }
                }]
            }
            return MockResponse(json.dumps(answer, ensure_ascii=False).encode("utf-8"))

        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=QUESTION),
        ), patch(
            "src.rag_engine.hybrid_retrieve", return_value=[item],
        ), patch(
            "src.rag_engine._youtube_archive_window_note", return_value="",
        ), patch(
            "src.rag_engine._youtube_source_ids_still_eligible", return_value=True,
        ), patch(
            "src.rag_engine.get_rag_llm_config",
            return_value={
                "model": "mock",
                "base_url": "https://mock.invalid",
                "api_key": "t",
                "timeout": "1",
            },
        ), patch(
            "src.rag_engine.urllib.request.urlopen", side_effect=mock_urlopen,
        ):
            result = answer_question_with_rag(
                QUESTION, source_types=("youtube",), top_k=1
            )

        self.assertTrue(prompts)
        self.assertIn("سفارة فلسطين", prompts[0])
        self.assertNotIn(TITLE, prompts[0])
        self.assertNotIn(SUMMARY, prompts[0])
        self.assertNotIn(TITLE, result["answer"])
        self.assertNotIn(SUMMARY, result["answer"])

    def test_extractive_fallback_does_not_use_video_title(self):
        item = youtube_item()
        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=QUESTION),
        ), patch(
            "src.rag_engine.hybrid_retrieve", return_value=[item],
        ), patch(
            "src.rag_engine._youtube_archive_window_note", return_value="",
        ), patch(
            "src.rag_engine._youtube_source_ids_still_eligible", return_value=True,
        ), patch(
            "src.rag_engine.get_rag_llm_config",
            return_value={
                "model": "mock",
                "base_url": "https://mock.invalid",
                "api_key": "t",
                "timeout": "1",
            },
        ), patch(
            "src.rag_engine.urllib.request.urlopen",
            side_effect=RuntimeError("offline"),
        ):
            result = answer_question_with_rag(
                QUESTION, source_types=("youtube",), top_k=1
            )

        self.assertIn("سفارة فلسطين", result["answer"])
        self.assertNotIn(TITLE, result["answer"])
        self.assertNotIn(SUMMARY, result["answer"])

    def test_stats_examples_exclude_youtube_metadata(self):
        with patch(
            "src.rag_engine.psycopg2.connect", return_value=FakeConnection(),
        ):
            html = _build_deterministic_stats_answer_html(
                retrieved_examples=[youtube_item(), newspaper_item()]
            )
        self.assertIn("خبر صحفي حقيقي", html)
        self.assertNotIn(TITLE, html)
        self.assertNotIn(SUMMARY, html)

    def test_stats_answer_does_not_cite_youtube_rows(self):
        youtube = youtube_item()
        newspaper = newspaper_item()
        question = "كم عدد الأخبار عن سفارة فلسطين؟"
        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="count_stats", original_query=question),
        ), patch(
            "src.rag_engine.hybrid_retrieve", return_value=[youtube, newspaper],
        ), patch(
            "src.rag_engine._build_deterministic_stats_answer_html",
            return_value="<strong>عدد الأخبار:</strong> 1",
        ), patch(
            "src.rag_engine._youtube_archive_window_note", return_value="",
        ):
            result = answer_question_with_rag(
                question,
                source_types=("newspaper", "youtube"),
                top_k=2,
            )

        # The deterministic count path is newspaper-only and does not attach
        # retrieved video rows as citations.
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["cited_indices"], [])
        self.assertNotIn(TITLE, result["answer"])
        self.assertNotIn(SUMMARY, result["answer"])


if __name__ == "__main__":
    unittest.main()
