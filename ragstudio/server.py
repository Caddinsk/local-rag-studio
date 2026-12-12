"""Threaded HTTP server exposing the Local RAG Studio REST API and Noir Web UI."""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import urlparse

from .engine import HybridRAGEngine
from .llm import generate_answer

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def create_server(host: str, port: int, engine: HybridRAGEngine) -> ThreadingHTTPServer:
    class RAGHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep console clean

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                html = STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/stats":
                self._send_json(HTTPStatus.OK, engine.stats())
                return
            if path == "/api/docs":
                self._send_json(HTTPStatus.OK, {"documents": engine.list_documents()})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/docs":
                title = str(body.get("title", "")).strip()
                content = str(body.get("content", ""))
                if not title or not content.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Both 'title' and 'content' are required."})
                    return
                try:
                    doc = engine.ingest_text(title=title, content=content)
                    self._send_json(HTTPStatus.CREATED, {"document": doc, "stats": engine.stats()})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/query":
                q = str(body.get("query", "")).strip()
                top_k = int(body.get("top_k", 5))
                t0 = time.perf_counter()
                hits = engine.hybrid_search(q, top_k=top_k)
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._send_json(HTTPStatus.OK, {"query": q, "latency_ms": ms, "results": hits})
                return

            if path == "/api/chat":
                q = str(body.get("question", "")).strip()
                if not q:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'question' is required."})
                    return
                top_k = int(body.get("top_k", 5))
                t0 = time.perf_counter()
                hits = engine.hybrid_search(q, top_k=top_k)
                ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                t1 = time.perf_counter()
                gen = generate_answer(
                    question=q,
                    chunks=hits,
                    provider=str(body.get("provider", "extractive")),
                    model=str(body.get("model", "llama3.2")),
                    api_key=str(body.get("api_key", "")),
                    base_url=str(body.get("base_url", "")),
                )
                gen_ms = round((time.perf_counter() - t1) * 1000.0, 2)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "question": q,
                        "answer": gen["answer"],
                        "provider": gen["provider"],
                        "model": gen["model"],
                        "retrieval_ms": ret_ms,
                        "generation_ms": gen_ms,
                        "sources": hits,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/docs/"):
                raw_id = path.split("/")[-1]
                if raw_id.isdigit():
                    deleted = engine.delete_document(int(raw_id))
                    self._send_json(HTTPStatus.OK, {"deleted": deleted, "stats": engine.stats()})
                    return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Document not found"})

    return ThreadingHTTPServer((host, port), RAGHandler)
