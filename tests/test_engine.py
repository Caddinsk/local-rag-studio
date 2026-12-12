import unittest
from pathlib import Path

from ragstudio.engine import HybridRAGEngine


class HybridEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = HybridRAGEngine(":memory:", max_chunk_chars=300, overlap_lines=1)

    def tearDown(self) -> None:
        self.engine.close()

    def test_ingest_hybrid_search_and_delete(self) -> None:
        d1 = self.engine.ingest_text("arch.md", "SQLite FTS5 provides BM25 keyword search.\nReciprocal Rank Fusion merges vector cosine similarity.")
        self.engine.ingest_text("deploy.md", "Ollama runs llama3.2 locally on port 11434 with complete privacy.")

        st = self.engine.stats()
        self.assertEqual(st["documents"], 2)
        self.assertGreaterEqual(st["chunks"], 2)

        hits = self.engine.hybrid_search("Reciprocal Rank Fusion BM25", top_k=3)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["title"], "arch.md")
        self.assertIn("#L", hits[0]["citation"])
        self.assertGreater(hits[0]["rrf_score"], 0)
        self.assertGreater(hits[0]["vector_score"], 0)

        self.assertTrue(self.engine.delete_document(d1["id"]))
        self.assertEqual(self.engine.stats()["documents"], 1)

    def test_ingest_samples_directory(self) -> None:
        samples = Path(__file__).resolve().parent.parent / "samples"
        docs = self.engine.ingest_directory(samples)
        self.assertEqual(len(docs), 2)
        hits = self.engine.hybrid_search("Ollama localhost 11434", top_k=2)
        self.assertEqual(hits[0]["title"], "deployment.md")


if __name__ == "__main__":
    unittest.main()
