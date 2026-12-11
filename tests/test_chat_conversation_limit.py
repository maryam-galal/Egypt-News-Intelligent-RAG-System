"""PostgreSQL-backed API regression tests for the durable four-question cap.

Run with RUN_CHAT_CONVERSATION_DB_TESTS=1 after applying migration 005.
Every conversation created by this suite is deleted during teardown.
"""

from __future__ import annotations

import importlib
import os
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.db_loader import get_db_config


RUN_DB_TESTS = os.getenv("RUN_CHAT_CONVERSATION_DB_TESTS") == "1"


@unittest.skipUnless(RUN_DB_TESTS, "set RUN_CHAT_CONVERSATION_DB_TESTS=1 to run PostgreSQL integration tests")
class ChatConversationLimitApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = importlib.import_module("api.app")

    def setUp(self):
        self.client = TestClient(self.api.app, raise_server_exceptions=False)
        self.conversation_ids: list[str] = []
        self.answer_patch = patch(
            "api.app.answer_question_with_rag",
            side_effect=lambda **_kwargs: {"answer": "mocked grounded answer", "sources": [], "cited_indices": []},
        )
        self.answer_patch.start()

    def tearDown(self):
        self.answer_patch.stop()
        if not self.conversation_ids:
            return
        import psycopg2

        conn = psycopg2.connect(**get_db_config(), connect_timeout=5)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM public.rag_conversations WHERE conversation_id = ANY(%s::uuid[])",
                    (self.conversation_ids,),
                )
            conn.commit()
        finally:
            conn.close()

    def new_conversation(self) -> dict:
        response = self.client.post("/api/rag/conversations")
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.conversation_ids.append(data["conversation_id"])
        self.assertEqual(data["question_count"], 0)
        self.assertEqual(data["remaining_questions"], 4)
        return data

    def ask(self, conversation_id: str, request_id: str | None = None, question: str = "Question"):
        return self.client.post(
            "/api/rag/ask",
            json={
                "question": question,
                "conversation_id": conversation_id,
                "request_id": request_id or str(uuid.uuid4()),
            },
        )

    def test_questions_one_through_four_are_accepted_and_fifth_sixth_rejected(self):
        conversation = self.new_conversation()
        conversation_id = conversation["conversation_id"]
        for expected_count in range(1, 5):
            response = self.ask(conversation_id)
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertEqual(data["question_count"], expected_count)
            self.assertEqual(data["remaining_questions"], 4 - expected_count)

        for _ in range(2):
            response = self.ask(conversation_id)
            self.assertEqual(response.status_code, 429)
            detail = response.json()["detail"]
            self.assertEqual(detail["code"], "question_limit_reached")
            self.assertEqual(detail["question_count"], 4)
            self.assertEqual(detail["remaining_questions"], 0)
        state = self.client.get(f"/api/rag/conversations/{conversation_id}").json()
        self.assertEqual(state["question_count"], 4)

    def test_idempotent_retry_returns_cached_answer_without_increment(self):
        conversation_id = self.new_conversation()["conversation_id"]
        request_id = str(uuid.uuid4())
        first = self.ask(conversation_id, request_id=request_id).json()
        retry = self.ask(conversation_id, request_id=request_id).json()
        self.assertEqual(first["answer"], retry["answer"])
        self.assertEqual(retry["question_count"], 1)
        self.assertEqual(self.client.get(f"/api/rag/conversations/{conversation_id}").json()["question_count"], 1)

    def test_request_id_cannot_be_reused_for_a_different_question(self):
        conversation_id = self.new_conversation()["conversation_id"]
        request_id = str(uuid.uuid4())
        self.assertEqual(self.ask(conversation_id, request_id, "Question A").status_code, 200)
        response = self.ask(conversation_id, request_id, "Question B")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.client.get(f"/api/rag/conversations/{conversation_id}").json()["question_count"], 1)

    def test_new_conversation_has_independent_zero_count_and_persisted_state(self):
        first = self.new_conversation()
        second = self.new_conversation()
        self.ask(first["conversation_id"])
        state_after_separate_read = self.client.get(f"/api/rag/conversations/{first['conversation_id']}").json()
        self.assertEqual(state_after_separate_read["question_count"], 1)
        self.assertNotEqual(first["conversation_id"], second["conversation_id"])
        self.assertEqual(self.client.get(f"/api/rag/conversations/{second['conversation_id']}").json()["question_count"], 0)

    def test_conversation_count_survives_api_module_restart(self):
        conversation_id = self.new_conversation()["conversation_id"]
        self.ask(conversation_id)
        restarted_api = importlib.reload(self.api)
        restarted_client = TestClient(restarted_api.app)
        state = restarted_client.get(f"/api/rag/conversations/{conversation_id}").json()
        self.assertEqual(state["question_count"], 1)
        self.assertEqual(state["remaining_questions"], 3)

    def test_failed_answer_does_not_consume_a_question(self):
        conversation_id = self.new_conversation()["conversation_id"]
        with patch("api.app.answer_question_with_rag", side_effect=RuntimeError("simulated generator failure")):
            response = self.ask(conversation_id)
        self.assertEqual(response.status_code, 500)
        state = self.client.get(f"/api/rag/conversations/{conversation_id}").json()
        self.assertEqual(state["question_count"], 0)

    def test_stream_endpoint_counts_completed_response_and_rejects_over_limit(self):
        conversation_id = self.new_conversation()["conversation_id"]

        def fake_stream(**_kwargs):
            import json
            payload = {"type": "final", "answer": "streamed", "sources": [], "cited_indices": []}
            yield f"data: {json.dumps(payload)}\n\n"
            yield 'data: {"type":"done"}\n\n'

        with patch("api.app.answer_question_with_rag_stream", side_effect=fake_stream):
            for count in range(1, 5):
                response = self.client.post(
                    "/api/rag/ask/stream",
                    json={"question": f"Q{count}", "conversation_id": conversation_id, "request_id": str(uuid.uuid4())},
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn(f'"question_count": {count}', response.text)
            rejected = self.client.post(
                "/api/rag/ask/stream",
                json={"question": "Q5", "conversation_id": conversation_id, "request_id": str(uuid.uuid4())},
            )
        self.assertEqual(rejected.status_code, 429)

    def test_concurrent_requests_cannot_exceed_four_questions(self):
        conversation_id = self.new_conversation()["conversation_id"]
        barrier = threading.Barrier(6)

        def slow_answer(**_kwargs):
            time.sleep(0.08)
            return {"answer": "serialized", "sources": [], "cited_indices": []}

        def submit(_index):
            barrier.wait(timeout=5)
            return self.ask(conversation_id)

        with patch("api.app.answer_question_with_rag", side_effect=slow_answer):
            with ThreadPoolExecutor(max_workers=6) as pool:
                responses = list(pool.map(submit, range(6)))
        self.assertEqual(sum(response.status_code == 200 for response in responses), 4)
        self.assertEqual(sum(response.status_code == 429 for response in responses), 2)
        self.assertEqual(self.client.get(f"/api/rag/conversations/{conversation_id}").json()["question_count"], 4)


if __name__ == "__main__":
    unittest.main()
