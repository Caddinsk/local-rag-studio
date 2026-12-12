import json
import threading
import unittest
import urllib.request

from ragstudio.engine import HybridRAGEngine
from ragstudio.server import create_server


class ServerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = HybridRAGEngine(":memory:")
        self.server = create_server("127.0.0.1", 0, self.engine)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.engine.close()

    def _req(self, method: str, path: str, payload: dict | None = None) -> dict:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_full_http_rag_flow(self) -> None:
        # 1. Ingest doc via POST /api/docs
        created = self._req("POST", "/api/docs", {
            "title": "guide.md",
            "content": "WinCenter limits CPU to 45 percent during low-power overnight game downloads."
        })
        self.assertEqual(created["stats"]["documents"], 1)

        # 2. Hybrid query via POST /api/query
        q = self._req("POST", "/api/query", {"query": "overnight CPU 45 percent", "top_k": 3})
        self.assertEqual(len(q["results"]), 1)
        self.assertEqual(q["results"][0]["title"], "guide.md")

        # 3. Extractive grounded RAG chat via POST /api/chat
        chat = self._req("POST", "/api/chat", {"question": "What CPU limit does WinCenter use?", "provider": "extractive"})
        self.assertIn("guide.md#L1-L1", chat["answer"])
        self.assertEqual(len(chat["sources"]), 1)

        # 4. Delete doc via DELETE /api/docs/{id}
        doc_id = created["document"]["id"]
        deleted = self._req("DELETE", f"/api/docs/{doc_id}")
        self.assertTrue(deleted["deleted"])
        self.assertEqual(deleted["stats"]["documents"], 0)


if __name__ == "__main__":
    unittest.main()
