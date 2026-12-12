#!/usr/bin/env python3
"""1-command launcher for local-rag-studio."""

from __future__ import annotations

import argparse
from pathlib import Path

from ragstudio.engine import HybridRAGEngine
from ragstudio.server import create_server


def main() -> int:
    parser = argparse.ArgumentParser(description="local-rag-studio — Zero-dependency Hybrid RAG Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--db", default="ragstudio.db", help="SQLite database path")
    parser.add_argument("--ingest", type=Path, default=None, help="Optional directory to ingest on startup")
    args = parser.parse_args()

    engine = HybridRAGEngine(db_path=args.db)
    if args.ingest and args.ingest.is_dir():
        docs = engine.ingest_directory(args.ingest)
        print(f"Indexed {len(docs)} document(s) from {args.ingest}")

    srv = create_server(args.host, args.port, engine)
    print(f"local-rag-studio running at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        srv.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
