"""Regression coverage for role attribution in sensitive Arabic news answers."""
import unittest
from unittest.mock import patch

from src.query_router import RoutedQuery
from src.rag_engine import _build_role_grounded_answer, _execute_answer_question_with_rag_unchecked


INCIDENT_SUMMARY = (
    "قررت جهات التحقيق تجديد حبس المتهمة في واقعة وفاة زوجها المحامي ونجليها لمدة 15 يوماً على ذمة التحقيقات. "
    "كشف تقرير الطب الشرعي عن وجود شبهة جنائية ووفاتهم نتيجة تعرضهم لمادة سامة. "
    "تم تشكيل فريق بحث لكشف ملابسات الواقعة، والتي اعترفت المتهمة فيها بوضع سم الفئران في الطعام لزوجها ونجليه بسبب الخلافات بينهما."
)


def article(summary=INCIDENT_SUMMARY, article_id=63748, source="القاهرة 24"):
    return {
        "article_id": article_id,
        "title": "تجديد حبس المتهمة في واقعة وفاة زوجها ونجليها بالوراق",
        "summary_generated": summary,
        "source_name": source,
        "category": "حوادث",
        "tone": "خبري موضوعي",
        "governorate": "الجيزة",
        "published_at": "2025-11-22T12:00:00+02:00",
        "canonical_url": "https://example.invalid/article/63748",
        "source_type": "newspaper",
        "source_id": "https://example.invalid/article/63748",
        "evidence_start_ms": None,
        "evidence_end_ms": None,
        "discourse_role": None,
        "score": 1.0,
        "chunks": [summary],
    }


class AnswerRoleGroundingTests(unittest.TestCase):
    def answer(self, retrieved, question=""):
        return _build_role_grounded_answer(question, retrieved, limit=5)

    def test_article_63748_preserves_husband_and_children_as_deceased(self):
        answer = self.answer([article()])
        self.assertIn("وفاة زوجها المحامي ونجليها", answer)
        self.assertIn("المتهمة", answer)
        self.assertIn("[1]", answer)
        self.assertNotRegex(answer, r"(?:وفاة|مقتل|مصرع)\s*(?:المتهمة|المرأة)")
        self.assertNotIn("نقلت إلى المستشفى", answer)

    def test_full_answer_path_uses_role_guardrail_and_skips_llm(self):
        question = "وفاة زوجها المحامي ونجليها"
        routed = RoutedQuery(intent="news_search", original_query=question)
        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", return_value=[article()]), \
             patch("src.rag_engine._call_with_backoff") as llm:
            result = _execute_answer_question_with_rag_unchecked(question, top_k=5)
        llm.assert_not_called()
        self.assertIn("وفاة زوجها المحامي ونجليها", result["answer"])
        self.assertIn("على ذمة التحقيقات", result["answer"])
        self.assertIn("[1]", result["answer"])

    def test_accusation_and_investigation_are_attributed_not_stated_as_conviction(self):
        answer = self.answer([article()])
        self.assertIn("على ذمة التحقيقات", answer)
        self.assertIn("شبهة جنائية", answer)
        self.assertIn("منقولة عن المصادر ولا تثبت الإدانة", answer)
        self.assertNotRegex(answer, r"(?:أدينت|ثبتت إدانتها|الجانية هي)")

    def test_insufficient_context_does_not_guess_person_roles(self):
        sparse = article("تواصل جهات التحقيق فحص ملابسات الواقعة وجمع أقوال الشهود.")
        answer = self.answer([sparse])
        self.assertIn("ولا يحدد النص بوضوح من اتُّهم أو من توفي", answer)
        self.assertIn("فلا يمكن الجزم به من هذه النصوص وحدها", answer)
        self.assertNotIn("المتهمة في واقعة وفاة زوجها", answer)

    def test_conflicting_sources_remain_separate_and_uncertainty_is_explicit(self):
        first = article("تقول جهة التحقيق إن المتهمة قيد التحقيق وإن زوجها توفي.", source="المصدر الأول")
        second = article("ذكر تقرير آخر أن الزوجة توفيت وأن الزوج يخضع للتحقيق.", article_id=63749, source="المصدر الثاني")
        answer = self.answer([first, second])
        self.assertIn("[1]", answer)
        self.assertIn("[2]", answer)
        self.assertIn("المتهمة قيد التحقيق", answer)
        self.assertIn("الزوجة توفيت", answer)
        self.assertIn("إذا اختلفت المصادر", answer)

    def test_witness_role_is_preserved_as_reported(self):
        witness = article("استمعت النيابة إلى أقوال الشاهد في الواقعة، ولم يحدد التقرير أسماء متهمين.")
        answer = self.answer([witness])
        self.assertIn("أقوال الشاهد", answer)
        self.assertIn("لم يحدد التقرير أسماء متهمين", answer)


if __name__ == "__main__":
    unittest.main()
