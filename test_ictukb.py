import json
import unittest
from unittest.mock import patch

import ictukb_client
import rag


class SharedKnowledgeBaseClientTests(unittest.TestCase):
    def test_search_sends_query_and_api_key_header(self) -> None:
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def read(self):
                return b'{"confidence":"high","results":[]}'

        with (
            patch.object(ictukb_client, "API_KEY", "test-key"),
            patch.object(
                ictukb_client.urllib.request, "urlopen", return_value=FakeResponse()
            ) as urlopen,
        ):
            result = ictukb_client.search("When does registration open?")

        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("X-api-key"), "test-key")
        self.assertEqual(request.get_header("User-agent"), "CampusAnswers/1.0")
        self.assertEqual(
            json.loads(request.data),
            {"query": "When does registration open?", "top_k": 5},
        )
        self.assertEqual(result["confidence"], "high")

    def test_search_requires_a_key(self) -> None:
        with (
            patch.object(ictukb_client, "API_KEY", ""),
            patch.object(ictukb_client.urllib.request, "urlopen") as urlopen,
        ):
            with self.assertRaises(ictukb_client.KnowledgeBaseError):
                ictukb_client.search("Question")
        urlopen.assert_not_called()


class SharedKnowledgeBaseAnswerTests(unittest.TestCase):
    def test_low_confidence_does_not_call_chat_model(self) -> None:
        response = {
            "confidence": "low",
            "results": [
                {
                    "text": "Possibly relevant information.",
                    "document": {
                        "id": "test-doc",
                        "title": "Test document",
                        "source_url": None,
                        "last_verified": "2026-11-17",
                        "stale": False,
                    },
                }
            ],
        }
        with (
            patch.object(rag, "API_KEY", "test-key"),
            patch.object(rag, "search_shared_kb", return_value=response),
            patch.object(rag, "_ollama_post") as generate,
        ):
            result = rag.answer_question("Question?")

        self.assertEqual(result["confidence"], "low")
        self.assertIn("could not find", result["answer"])
        self.assertEqual(result["sources"][0]["title"], "Test document")
        generate.assert_not_called()

    def test_high_confidence_answers_and_warns_for_stale_sources(self) -> None:
        response = {
            "confidence": "high",
            "results": [
                {
                    "text": "Registration starts in September.",
                    "document": {
                        "id": "registration",
                        "title": "Registration guide",
                        "source_url": "https://example.edu/registration",
                        "last_verified": "2026-11-17",
                        "stale": True,
                    },
                }
            ],
        }
        with (
            patch.object(rag, "API_KEY", "test-key"),
            patch.object(rag, "search_shared_kb", return_value=response),
            patch.object(
                rag,
                "_ollama_post",
                return_value={"response": "Registration starts in September [1]."},
            ) as generate,
        ):
            result = rag.answer_question("When does registration start?")

        prompt = generate.call_args.args[1]["prompt"]
        self.assertIn("Registration starts in September.", prompt)
        self.assertIn("out of date", result["answer"])
        self.assertEqual(
            result["sources"][0]["source_url"],
            "https://example.edu/registration",
        )
        self.assertTrue(result["sources"][0]["stale"])


if __name__ == "__main__":
    unittest.main()
