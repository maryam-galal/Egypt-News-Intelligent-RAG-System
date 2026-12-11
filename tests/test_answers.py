import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@unittest.skipUnless(
    os.environ.get("RUN_MANUAL_RAG_SMOKE") == "1",
    "Manual smoke test: requires local DB/LLM and prints Arabic answers.",
)
class ManualRagAnswersSmokeTests(unittest.TestCase):
    def test_manual_smoke_queries(self):
        from src.rag_engine import answer_question_with_rag

        test_queries = [
            "ما عدد الاخبار السياسيه؟",
            "ما اهم خبرين اليوم",
            "طب ما اهم 4 اخبار اليوم",
        ]

        for q in test_queries:
            res = answer_question_with_rag(q)
            self.assertIsInstance(res, dict)
            self.assertIn("answer", res)
            self.assertIn("sources", res)


if __name__ == "__main__":
    unittest.main()

