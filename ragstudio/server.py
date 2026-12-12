"""Threaded HTTP server exposing the Local RAG Studio REST API, OpenAI-compatible /v1/chat/completions, and Noir Web UI."""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

from .engine import HybridRAGEngine
from .llm import generate_answer

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def create_server(host: str, port: int, engine: HybridRAGEngine) -> ThreadingHTTPServer:
    class RAGHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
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
            if path.startswith("/api/docs/"):
                raw_id = path.split("/")[-1]
                if raw_id.isdigit():
                    doc = engine.get_document(int(raw_id))
                    if doc:
                        self._send_json(HTTPStatus.OK, {"document": doc})
                        return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Document not found"})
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

            if path == "/api/ingest-dir":
                dir_str = str(body.get("path", "")).strip()
                target = Path(dir_str).expanduser()
                if not dir_str or not target.is_dir():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Directory not found: {dir_str}"})
                    return
                docs = engine.ingest_directory(target)
                self._send_json(HTTPStatus.OK, {"ingested": len(docs), "stats": engine.stats()})
                return

            if path == "/api/query":
                q = str(body.get("query", "")).strip()
                top_k = int(body.get("top_k", 5))
                mode = str(body.get("mode", "hybrid"))
                t0 = time.perf_counter()
                hits = engine.hybrid_search(q, top_k=top_k, mode=mode)
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._send_json(HTTPStatus.OK, {"query": q, "mode": mode, "latency_ms": ms, "results": hits})
                return

            if path == "/api/chat":
                q = str(body.get("question", "")).strip()
                if not q:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'question' is required."})
                    return
                top_k = int(body.get("top_k", 5))
                mode = str(body.get("mode", "hybrid"))
                history = body.get("history") if isinstance(body.get("history"), list) else None

                t0 = time.perf_counter()
                hits = engine.hybrid_search(q, top_k=top_k, mode=mode)
                ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                t1 = time.perf_counter()
                gen = generate_answer(
                    question=q,
                    chunks=hits,
                    provider=str(body.get("provider", "extractive")),
                    model=str(body.get("model", "llama3.2")),
                    api_key=str(body.get("api_key", "")),
                    base_url=str(body.get("base_url", "")),
                    history=history,
                )
                gen_ms = round((time.perf_counter() - t1) * 1000.0, 2)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "question": q,
                        "answer": gen["answer"],
                        "provider": gen["provider"],
                        "model": gen["model"],
                        "mode": mode,
                        "retrieval_ms": ret_ms,
                        "generation_ms": gen_ms,
                        "sources": hits,
                    },
                )
                return

            # OpenAI-compatible RAG endpoint: POST /v1/chat/completions
            if path == "/v1/chat/completions":
                msgs: List[Dict[str, Any]] = body.get("messages") or []
                user_msgs = [str(m.get("content", "")) for m in msgs if m.get("role") == "user"]
                if not user_msgs:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "No user message found"}})
                    return
                question = user_msgs[-1]
                prior = [m for m in msgs[:-1] if m.get("role") in {"user", "assistant"}]
                top_k = int(body.get("top_k", 5))
                mode = str(body.get("rag_mode", "hybrid"))
                prov = str(body.get("provider", "extractive"))
                model = str(body.get("model", "local-rag"))
                auth = self.headers.get("Authorization", "")
                api_key = auth.replace("Bearer ", "").strip() if auth.startswith("Bearer ") else ""

                hits = engine.hybrid_search(question, top_k=top_k, mode=mode)
                gen = generate_answer(
                    question=question,
                    chunks=hits,
                    provider=prov,
                    model=model,
                    api_key=api_key,
                    history=prior,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": f"chatcmpl-rag-{int(time.time())}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": gen["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": gen["answer"]},
                                "finish_reason": "stop",
                            }
                        ],
                        "rag_sources": [h["citation"] for h in hits],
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
