"""Unit tests for the source-neutral document contracts (no network or DB)."""

from datetime import datetime, timezone
import unittest

from src.documents import (
    DocumentText,
    EvidenceReference,
    PermissionGrant,
    PermissionOperation,
    SourceDocument,
    SourceType,
    TextProvenance,
    analyze_permitted_document,
    citation_for,
    to_legacy_article_input,
)


class DocumentContractTests(unittest.TestCase):
    def test_newspaper_adapter_preserves_existing_analyzer_fields(self):
        document = SourceDocument(
            source_type=SourceType.NEWSPAPER,
            source_id="https://news.example/article/1",
            original_url="https://news.example/article/1",
            title="Headline",
            source_name="Daily News",
            published_at=datetime(2026, 1, 2, 9, 0, tzinfo=timezone.utc),
            language="ar",
            evidence=(EvidenceReference("https://news.example/article/1", "publisher_article", "organization_primary"),),
        )
        text = DocumentText(
            kind="article_text",
            provenance=TextProvenance.PUBLISHER_ARTICLE,
            text="Article body",
        )

        payload = to_legacy_article_input(document, text)

        self.assertEqual(payload["canonical_url"], document.original_url)
        self.assertEqual(payload["article_text"], text.text)
        self.assertEqual(payload["source_name"], "Daily News")
        self.assertEqual(payload["source_type"], "newspaper")
        self.assertEqual(payload["evidence"][0]["role"], "publisher_article")

    def test_youtube_analysis_fails_closed_without_matching_grant(self):
        document = SourceDocument(
            source_type="youtube",
            source_id="video-id",
            original_url="https://www.youtube.com/watch?v=video-id",
            title="Video",
            source_name="News Channel",
            channel_id="channel-id",
        )
        text = DocumentText(
            kind="transcript",
            provenance=TextProvenance.LICENSED_PROVIDER_TRANSCRIPT,
            text="Licensed transcript",
            grant_reference="license-123",
        )

        with self.assertRaises(PermissionError):
            to_legacy_article_input(document, text)

        retain_only = PermissionGrant(
            grant_reference="license-123",
            granted_by="publisher",
            allowed_operations=frozenset({PermissionOperation.RETAIN}),
        )
        with self.assertRaises(PermissionError):
            to_legacy_article_input(document, text, grant=retain_only)

    def test_youtube_requires_per_operation_active_grant(self):
        document = SourceDocument(
            source_type=SourceType.YOUTUBE,
            source_id="video-id",
            original_url="https://www.youtube.com/watch?v=video-id",
            title="Video",
            source_name="News Channel",
            channel_id="channel-id",
        )
        text = DocumentText(
            kind="transcript",
            provenance=TextProvenance.CREATOR_PROVIDED_CAPTION,
            text="Creator-provided transcript",
            grant_reference="grant-456",
        )
        grant = PermissionGrant(
            grant_reference="grant-456",
            granted_by="content owner",
            allowed_operations=frozenset({PermissionOperation.ANALYZE}),
        )

        result = to_legacy_article_input(document, text, grant=grant)

        self.assertEqual(result["source_type"], "youtube")
        self.assertEqual(result["source_id"], "video-id")
        self.assertEqual(result["article_text"], "Creator-provided transcript")

    def test_summary_is_representable_but_not_sent_as_source_evidence(self):
        document = SourceDocument(
            source_type=SourceType.NEWSPAPER,
            source_id="https://news.example/article/2",
            original_url="https://news.example/article/2",
            title="Existing article",
            source_name="Daily News",
        )
        summary = DocumentText(
            kind="summary",
            provenance=TextProvenance.MODEL_GENERATED_SUMMARY,
            text="Existing generated summary",
        )

        self.assertTrue(summary.is_usable_for(document, PermissionOperation.RETRIEVE, None))
        with self.assertRaises(ValueError):
            to_legacy_article_input(document, summary)

        youtube_document = SourceDocument(
            source_type=SourceType.YOUTUBE,
            source_id="video-id",
            original_url="https://www.youtube.com/watch?v=video-id",
            title="Video",
            source_name="Channel",
            channel_id="channel-id",
        )
        youtube_summary = DocumentText(
            kind="summary",
            provenance=TextProvenance.MODEL_GENERATED_SUMMARY,
            text="Summary",
            grant_reference="grant-summary",
        )
        analyze_grant = PermissionGrant(
            grant_reference="grant-summary",
            granted_by="owner",
            allowed_operations=frozenset({PermissionOperation.ANALYZE}),
        )
        self.assertFalse(youtube_summary.is_usable_for(youtube_document, PermissionOperation.ANALYZE, analyze_grant))
        with self.assertRaises(PermissionError):
            analyze_permitted_document(youtube_document, youtube_summary, lambda *_: {})

    def test_shared_analyzer_gate_and_source_specific_original_link(self):
        document = SourceDocument(
            source_type=SourceType.YOUTUBE,
            source_id="stable-video-id",
            original_url="https://www.youtube.com/watch?v=stable-video-id",
            title="Video headline",
            source_name="Channel",
            channel_id="stable-channel-id",
        )
        text = DocumentText(
            kind="transcript",
            provenance=TextProvenance.LICENSED_PROVIDER_TRANSCRIPT,
            text="Authorized transcript",
            grant_reference="grant-789",
        )
        grant = PermissionGrant(
            grant_reference="grant-789",
            granted_by="content owner",
            allowed_operations=frozenset({PermissionOperation.ANALYZE}),
        )
        calls = []

        with self.assertRaises(PermissionError):
            analyze_permitted_document(document, text, lambda *_: calls.append("called"))
        self.assertEqual(calls, [])

        result = analyze_permitted_document(document, text, lambda doc, body: {"source": doc.source_id, "text": body.text}, grant=grant)
        citation = citation_for(document)
        self.assertEqual(result["source"], "stable-video-id")
        self.assertEqual(citation.original_url, document.original_url)
        self.assertEqual(citation.source_type, SourceType.YOUTUBE)

    def test_youtube_string_source_type_cannot_bypass_authorization_gate(self):
        document = SourceDocument(
            source_type="youtube",
            source_id="video-id",
            original_url="https://www.youtube.com/watch?v=video-id",
            title="Video",
            source_name="Channel",
            channel_id="channel-id",
        )
        text = DocumentText(
            kind="transcript",
            provenance="licensed_provider_transcript",
            text="Transcript",
            grant_reference="license",
        )
        self.assertIs(document.source_type, SourceType.YOUTUBE)
        with self.assertRaises(PermissionError):
            to_legacy_article_input(document, text)


if __name__ == "__main__":
    unittest.main()
