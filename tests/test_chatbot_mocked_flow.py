"""Full chatbot answer-path tests with a mocked router, retriever, and generator."""
import json
import unittest
from io import BytesIO
from unittest.mock import patch

from src.query_router import RoutedQuery
from src.rag_engine import (
    _GLOBAL_RAG_CACHE,
    _execute_answer_question_with_rag,
    answer_question_with_rag,
)


QUESTION = "Summarize the river project reports"


def newspaper_row():
    return {
        "article_id": 901, "title": "River project report", "summary_generated": "The river project was approved.",
        "source_name": "Synthetic Newspaper", "category": "News", "tone": "neutral", "governorate": None,
        "published_at": "2026-01-02T10:00:00+00:00", "canonical_url": "https://paper.example.invalid/river-project",
        "source_type": "newspaper", "source_id": "https://paper.example.invalid/river-project",
        "evidence_start_ms": None, "evidence_end_ms": None, "discourse_role": None,
        "score": 1.0, "chunks": ["Newspaper evidence: the river project was approved."],
    }


def video_row():
    return {
        "article_id": 902, "title": "River project interview", "summary_generated": "A guest discussed the river project.",
        "source_name": "Synthetic News Channel", "category": "News", "tone": "neutral", "governorate": None,
        "published_at": "2026-01-03T11:00:00+00:00", "canonical_url": "https://www.youtube.com/watch?v=synthetic-video-42",
        "source_type": "youtube", "source_id": "synthetic-video-42",
        "evidence_start_ms": 12500, "evidence_end_ms": 17100, "discourse_role": "interview",
        "score": 0.9, "chunks": ["[12500-17100 ms][interview][Guest] The river project begins next month."],
    }


class MockResponse(BytesIO):
    def __enter__(self): return self
    def __exit__(self, *_args): self.close()


class MockedChatbotFlowTests(unittest.TestCase):
    def generate(self, retrieved, answer):
        prompts = []
        def mock_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode("utf-8"))
            prompts.append(payload["messages"][1]["content"])
            response = {"choices": [{"message": {"content": answer}}]}
            return MockResponse(json.dumps(response).encode("utf-8"))

        routed = RoutedQuery(intent="news_search", original_query=QUESTION)
        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", return_value=retrieved), \
             patch("src.rag_engine.get_rag_llm_config", return_value={"model":"mock", "base_url":"https://mock.invalid", "api_key":"test", "timeout":"1"}), \
             patch("src.rag_engine.urllib.request.urlopen", side_effect=mock_urlopen), \
             patch("src.rag_engine._youtube_source_ids_still_eligible", return_value=True):
            result = _execute_answer_question_with_rag(QUESTION, top_k=5)
        return result, prompts

    def test_newspaper_only_answer_uses_retrieved_passage_and_cites_publisher(self):
        result, prompts = self.generate([newspaper_row()], "The newspaper reports approval [1].")
        self.assertIn("Newspaper evidence: the river project was approved.", prompts[0])
        self.assertNotIn("next month", prompts[0])
        self.assertEqual(result["sources"][0]["source_type"], "newspaper")
        self.assertEqual(result["sources"][0]["canonical_url"], newspaper_row()["canonical_url"])

    def test_video_only_answer_preserves_channel_url_date_timestamp_and_evidence(self):
        result, prompts = self.generate([video_row()], "The interview guest says work starts next month [1].")
        source = result["sources"][0]
        self.assertIn("The river project begins next month.", prompts[0])
        self.assertNotIn("[12500-17100 ms]", prompts[0])
        self.assertNotIn("[interview][Guest]", prompts[0])
        self.assertEqual(source["source_name"], "Synthetic News Channel")
        self.assertEqual(source["title"], "River project interview")
        self.assertEqual(source["canonical_url"], "https://www.youtube.com/watch?v=synthetic-video-42")
        self.assertEqual(source["published_at"], "2026-01-03T11:00:00+00:00")
        self.assertEqual(source["evidence_start_ms"], 12500)
        self.assertEqual(source["timestamp_url"], "https://www.youtube.com/watch?v=synthetic-video-42&t=12")
        self.assertIn("interview", source["discourse_role"])

    def test_video_citation_quote_exposes_retrieved_transcript_passage(self):
        result, _ = self.generate([video_row()], "The guest expects work next month [1].")
        self.assertIn("The river project begins next month", result["sources"][0]["supporting_quote"])

    def test_mixed_answer_cites_both_sources_and_context_contains_only_retrieved_evidence(self):
        result, prompts = self.generate([newspaper_row(), video_row()], "The paper confirms approval [1], while the interview guest expects work next month [2].")
        self.assertIn("Newspaper evidence: the river project was approved.", prompts[0])
        self.assertIn("The river project begins next month.", prompts[0])
        self.assertNotIn("[12500-17100 ms]", prompts[0])
        self.assertNotIn("[interview][Guest]", prompts[0])
        self.assertIn("نوع المصدر: صحيفة", prompts[0])
        self.assertIn("نوع المصدر: فيديو يوتيوب", prompts[0])
        self.assertIn("ملخص المصدر: The river project was approved.", prompts[0])
        self.assertIn("لا تنسب معلومة أو رقمًا ورد في مرجع إلى مرجع آخر", prompts[0])
        self.assertNotIn("UNRETRIEVED SECRET", prompts[0])
        self.assertEqual({source["source_type"] for source in result["sources"]}, {"newspaper", "youtube"})
        self.assertIn("[2]", result["answer"])
        self.assertEqual(result["sources"][1]["canonical_url"], video_row()["canonical_url"])

    def test_cached_answer_is_invalidated_when_video_permission_is_revoked(self):
        question = "Cached question after revocation"
        _GLOBAL_RAG_CACHE.clear()
        _GLOBAL_RAG_CACHE.set(question, {"answer":"stale", "sources":[video_row()]})
        try:
            fresh = {"answer":"fresh", "sources":[video_row()], "cited_indices":[1], "chunks_used":1}
            with patch("src.rag_engine._execute_answer_question_with_rag_unchecked", return_value=fresh), \
                 patch("src.rag_engine._youtube_source_ids_still_eligible", return_value=False):
                result = answer_question_with_rag(question)
            self.assertEqual(result["sources"], [])
            self.assertNotEqual(result["answer"], "stale")
        finally:
            _GLOBAL_RAG_CACHE.clear()

    def test_permission_revalidation_suppresses_answer_after_revoke(self):
        fresh = {"answer":"uses restricted evidence [1]", "sources":[video_row()], "cited_indices":[1], "chunks_used":1}
        with patch("src.rag_engine._execute_answer_question_with_rag_unchecked", return_value=fresh), \
             patch("src.rag_engine._youtube_source_ids_still_eligible", return_value=False):
            result = _execute_answer_question_with_rag(QUESTION)
        self.assertEqual(result["sources"], [])
        self.assertNotIn("restricted evidence", result["answer"])

    def test_video_answer_tokens_are_not_streamed_before_permission_revalidation(self):
        emitted = []
        def unchecked(*args, **kwargs):
            callback = kwargs.get("stream_callback")
            if callback:
                callback("restricted token")
            return {"answer":"restricted answer", "sources":[video_row()], "cited_indices":[1], "chunks_used":1}
        with patch("src.rag_engine._execute_answer_question_with_rag_unchecked", side_effect=unchecked), \
             patch("src.rag_engine._youtube_source_ids_still_eligible", return_value=False):
            result = _execute_answer_question_with_rag(QUESTION, stream_callback=emitted.append)
        self.assertEqual(emitted, [])
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
