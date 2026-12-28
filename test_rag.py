import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag


class ChunkTextTests(unittest.TestCase):
    def test_installed_ollama_latest_tag_matches_untagged_config(self) -> None:
        self.assertTrue(
            rag.model_is_installed("nomic-embed-text", {"nomic-embed-text:latest"})
        )
        self.assertFalse(
            rag.model_is_installed("nomic-embed-text:custom", {"nomic-embed-text:latest"})
        )

    def test_empty_text_has_no_chunks(self) -> None:
        self.assertEqual(rag.chunk_text(" \n\t "), [])

    def test_chunks_overlap_and_cover_the_input(self) -> None:
        text = " ".join(f"word{i}" for i in range(120))
        chunks = rag.chunk_text(text, chunk_size=100, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        self.assertTrue(all(left[-20:] == right[:20] for left, right in zip(chunks, chunks[1:])))
        self.assertIn("word119", chunks[-1])

    def test_invalid_chunk_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rag.chunk_text("some text", chunk_size=10, overlap=10)


class RetrievalTests(unittest.TestCase):
    def test_empty_knowledge_base_does_not_call_ollama(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(rag, "DATABASE_PATH", Path(directory) / "test.sqlite3"):
                rag.initialize_database()
                with patch.object(rag, "_embed") as embed:
                    result = rag.answer_question("When is registration?")

                self.assertEqual(result["sources"], [])
                self.assertIn("Upload a PDF", result["answer"])
                embed.assert_not_called()

    def test_documents_are_persisted_and_ranked_by_similarity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(rag, "DATABASE_PATH", Path(directory) / "test.sqlite3"):
                rag.initialize_database()
                with patch.object(
                    rag,
                    "_embed",
                    side_effect=[[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 0.0]]],
                ):
                    first = rag.ingest_document("fruit.txt", "Apples grow on trees.")
                    second = rag.ingest_document("ocean.txt", "Whales live in the sea.")
                    duplicate = rag.ingest_document("copy.txt", "Apples grow on trees.")
                    results = rag.retrieve("Where do apples grow?")

                self.assertFalse(first["duplicate"])
                self.assertFalse(second["duplicate"])
                self.assertTrue(duplicate["duplicate"])
                self.assertEqual([item["filename"] for item in results], ["fruit.txt", "ocean.txt"])
                self.assertEqual(rag.knowledge_base_stats(), {"documents": 2, "chunks": 2})


if __name__ == "__main__":
    unittest.main()
