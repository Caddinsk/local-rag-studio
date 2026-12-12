import unittest
from pathlib import Path

from ragstudio.engine import HybridRAGEngine


class HybridEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = HybridRAGEngine(":memory:", max_chunk_chars=300, overlap_lines=1)

    def tearDown(self) -> None:
        self.engine.close()

    def test_hybrid_bm25_vector_modes_and_get_doc(self) -> None:
        d1 = self.engine.ingest_text("arch.md", "# Search\nSQLite FTS5 provides BM25 keyword search.\nReciprocal Rank Fusion merges vector cosine similarity.")
        self.engine.ingest_text("deploy.md", "# Local\nOllama runs llama3.2 locally on port 11434 with complete privacy.")

        full = self.engine.get_document(d1["id"])
        self.assertIsNotNone(full)
        self.assertIn("Reciprocal Rank Fusion", full["content"])

        for mode in ("hybrid", "bm25", "vector"):
            hits = self.engine.hybrid_search("Reciprocal Rank Fusion BM25", top_k=3, mode=mode)
            self.assertGreaterEqual(len(hits), 1, f"mode={mode} returned no hits")
            self.assertEqual(hits[0]["title"], "arch.md")
            self.assertEqual(hits[0]["mode"], mode)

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
