"""Hybrid RAG retrieval engine: SQLite FTS5 (BM25) + TF-IDF Cosine Similarity + Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .chunker import chunk_text

TOKEN_RE = re.compile(r"[a-zA-Z0-9_à-úÀ-Ú]{2,}")
SUPPORTED_EXTS = {
    ".md", ".txt", ".py", ".go", ".php", ".lua", ".cs", ".js", ".ts",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".sql", ".csv", ".html", ".css",
}


def tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


class HybridRAGEngine:
    def __init__(self, db_path: str = ":memory:", max_chunk_chars: int = 800, overlap_lines: int = 2) -> None:
        self.db_path = db_path
        self.max_chunk_chars = max_chunk_chars
        self.overlap_lines = overlap_lines
        if db_path != ":memory:":
            Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                source_path TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                section TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                content,
                section,
                content='chunks',
                content_rowid='id'
            );
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, content, section) VALUES (new.id, new.content, new.section);
            END;
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, content, section) VALUES ('delete', old.id, old.content, old.section);
            END;
            """
        )
        self.conn.commit()

    def ingest_text(self, title: str, content: str, source_path: str = "") -> Dict[str, Any]:
        chunks = chunk_text(content, max_chars=self.max_chunk_chars, overlap_lines=self.overlap_lines)
        if not chunks:
            raise ValueError("Document contains no indexable text.")

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat()
        cur = self.conn.cursor()

        existing = cur.execute("SELECT id FROM documents WHERE title = ?", (title,)).fetchone()
        if existing:
            cur.execute("DELETE FROM documents WHERE id = ?", (existing["id"],))

        cur.execute(
            """
            INSERT INTO documents (title, source_path, content, content_hash, char_count, chunk_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (title, source_path, content, content_hash, len(content), len(chunks), now),
        )
        doc_id = cur.lastrowid

        cur.executemany(
            "INSERT INTO chunks (doc_id, chunk_index, start_line, end_line, section, content) VALUES (?, ?, ?, ?, ?, ?)",
            [(doc_id, c.chunk_index, c.start_line, c.end_line, c.section, c.content) for c in chunks],
        )
        self.conn.commit()
        return {
            "id": doc_id,
            "title": title,
            "source_path": source_path,
            "char_count": len(content),
            "chunk_count": len(chunks),
            "created_at": now,
        }

    def ingest_directory(self, directory: Path) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        root = directory.expanduser().resolve()
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
                continue
            if any(part.startswith(".") or part in {"node_modules", "__pycache__", "venv", ".venv"} for part in path.parts):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                if not text.strip():
                    continue
                rel = path.relative_to(root).as_posix()
                results.append(self.ingest_text(title=rel, content=text, source_path=str(path)))
            except OSError:
                continue
        return results

    def list_documents(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, title, source_path, char_count, chunk_count, created_at FROM documents ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT id, title, source_path, content, char_count, chunk_count, created_at FROM documents WHERE id = ?",
            (int(doc_id),),
        ).fetchone()
        return dict(row) if row else None

    def delete_document(self, doc_id: int) -> bool:
        cur = self.conn.execute("DELETE FROM documents WHERE id = ?", (int(doc_id),))
        self.conn.commit()
        return cur.rowcount > 0

    def stats(self) -> Dict[str, Any]:
        d_row = self.conn.execute("SELECT COUNT(*) AS docs, COALESCE(SUM(char_count), 0) AS chars FROM documents").fetchone()
        c_row = self.conn.execute("SELECT COUNT(*) AS chunks FROM chunks").fetchone()
        return {
            "documents": int(d_row["docs"]),
            "chunks": int(c_row["chunks"]),
            "total_chars": int(d_row["chars"]),
        }

    def hybrid_search(self, query: str, top_k: int = 5, mode: str = "hybrid", rrf_k: int = 60) -> List[Dict[str, Any]]:
        """Supports mode='hybrid' (BM25 + TF-IDF Cosine RRF), 'bm25', or 'vector'."""
        mode = (mode or "hybrid").lower().strip()
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        # 1. Sparse Keyword Search via SQLite FTS5 BM25
        bm25_ranks: Dict[int, int] = {}
        if mode in {"hybrid", "bm25"}:
            fts_query = " OR ".join(f'"{t}"*' for t in dict.fromkeys(q_tokens))
            try:
                bm25_rows = self.conn.execute(
                    """
                    SELECT rowid AS cid, bm25(chunks_fts) AS score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY score
                    LIMIT 50
                    """,
                    (fts_query,),
                ).fetchall()
                for rank_idx, r in enumerate(bm25_rows, start=1):
                    bm25_ranks[int(r["cid"])] = rank_idx
            except sqlite3.OperationalError:
                pass

        # 2. Load chunks & compute pure-Python TF-IDF Cosine Similarity
        all_chunks = self.conn.execute(
            """
            SELECT c.id, c.doc_id, d.title, c.chunk_index, c.start_line, c.end_line, c.section, c.content
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            """
        ).fetchall()
        if not all_chunks:
            return []

        chunk_meta: Dict[int, sqlite3.Row] = {int(r["id"]): r for r in all_chunks}
        vec_rank_map: Dict[int, int] = {}
        vec_score_map: Dict[int, float] = {}

        if mode in {"hybrid", "vector"}:
            n_docs = len(all_chunks)
            chunk_tfs: Dict[int, Counter] = {}
            df: Counter = Counter()

            for row in all_chunks:
                cid = int(row["id"])
                toks = tokenize(f"{row['section']} {row['content']}")
                tf = Counter(toks)
                chunk_tfs[cid] = tf
                for term in tf.keys():
                    df[term] += 1

            q_tf = Counter(q_tokens)
            q_vec: Dict[str, float] = {}
            for term, cnt in q_tf.items():
                idf = math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0)) + 1.0
                q_vec[term] = (1.0 + math.log(cnt)) * idf
            q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

            vec_scores: List[Tuple[int, float]] = []
            for cid, tf in chunk_tfs.items():
                dot = 0.0
                c_norm_sq = 0.0
                for term, cnt in tf.items():
                    idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
                    w = (1.0 + math.log(cnt)) * idf
                    c_norm_sq += w * w
                    if term in q_vec:
                        dot += w * q_vec[term]
                if dot > 0.0:
                    vec_scores.append((cid, dot / (math.sqrt(c_norm_sq) * q_norm)))

            vec_scores.sort(key=lambda pair: pair[1], reverse=True)
            vec_rank_map = {cid: idx for idx, (cid, _) in enumerate(vec_scores, start=1)}
            vec_score_map = {cid: sc for cid, sc in vec_scores}

        # 3. Fusion / Final Ranking
        candidate_ids = set(bm25_ranks.keys()) | set(vec_rank_map.keys())
        fused: List[Dict[str, Any]] = []
        for cid in candidate_ids:
            b_rank = bm25_ranks.get(cid)
            v_rank = vec_rank_map.get(cid)
            rrf = 0.0
            if b_rank is not None:
                rrf += 1.0 / (rrf_k + b_rank)
            if v_rank is not None:
                rrf += 1.0 / (rrf_k + v_rank)

            row = chunk_meta[cid]
            fused.append(
                {
                    "chunk_id": cid,
                    "doc_id": int(row["doc_id"]),
                    "title": row["title"],
                    "section": row["section"],
                    "citation": f"{row['title']}#L{row['start_line']}-L{row['end_line']}",
                    "start_line": int(row["start_line"]),
                    "end_line": int(row["end_line"]),
                    "content": row["content"],
                    "bm25_rank": b_rank,
                    "vector_score": round(vec_score_map.get(cid, 0.0), 4),
                    "rrf_score": round(rrf, 5),
                    "mode": mode,
                }
            )

        if mode == "vector":
            fused.sort(key=lambda item: item["vector_score"], reverse=True)
        elif mode == "bm25":
            fused.sort(key=lambda item: item["bm25_rank"] or 999999)
        else:
            fused.sort(key=lambda item: (item["rrf_score"], item["vector_score"]), reverse=True)

        return fused[: max(1, min(20, int(top_k)))]

    def close(self) -> None:
        self.conn.close()
