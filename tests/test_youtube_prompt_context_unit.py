"""Unit tests for the bounded YouTube transcript prompt context."""
import unittest

from src.rag_engine import _youtube_prompt_context


class YouTubePromptContextTests(unittest.TestCase):
    def test_anchor_window_survives_tight_character_budget(self):
        early = [
            (index * 1000, f"مباراه المغرب والنيجر حديث مطول بلا نتيجة رقم {index}")
            for index in range(40)
        ]
        anchor = [
            (400000, "المنتخب المغربي حقق الانتصار بهدف مقابل لا شيء"),
            (401000, "هدف عبد الله وزان بعد اسيست من ابراهيم دياز"),
            (402000, "وتأهل رسميا إلى نهائيات كأس أفريقيا"),
        ]
        item = {
            "_timed_chunks": [
                (text, start, start + 900) for start, text in early + anchor
            ],
            "evidence_start_ms": 400000,
        }

        context = _youtube_prompt_context(
            item,
            {"مباراه", "مغرب", "نيجر", "نتيجه"},
            max_chars=200,
        )

        self.assertIn("الانتصار", context)
        self.assertLessEqual(len(context), 260)

    def test_no_timed_chunks_falls_back_to_joined_chunks(self):
        item = {
            "chunks": ["[0-1000 ms][unknown] النص الأول", "[1000-2000 ms][unknown] النص الثاني"],
            "evidence_start_ms": 0,
        }
        context = _youtube_prompt_context(item, set(), max_chars=500)
        self.assertIn("النص الأول", context)
        self.assertIn("النص الثاني", context)


if __name__ == "__main__":
    unittest.main()
