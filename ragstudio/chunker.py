"""Line-aware text & code chunker with configurable window size and overlap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class TextChunk:
    chunk_index: int
    content: str
    start_line: int
    end_line: int


def chunk_text(text: str, max_chars: int = 800, overlap_lines: int = 2) -> List[TextChunk]:
    """Splits text into overlapping line-bounded chunks while preserving exact line ranges."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not any(ln.strip() for ln in lines):
        return []

    chunks: List[TextChunk] = []
    n = len(lines)
    i = 0
    idx = 0

    while i < n:
        # Skip leading blank lines for clean chunk boundaries
        while i < n and not lines[i].strip():
            i += 1
        if i >= n:
            break

        start = i
        buf: List[str] = []
        char_count = 0

        while i < n:
            line = lines[i]
            projected = char_count + len(line) + (1 if buf else 0)
            if buf and projected > max_chars:
                break
            buf.append(line)
            char_count = projected
            i += 1

        content = "\n".join(buf).strip()
        if content:
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    content=content,
                    start_line=start + 1,
                    end_line=i,
                )
            )
            idx += 1

        # Step back by overlap_lines if more lines remain
        if i < n and overlap_lines > 0 and (i - start) > overlap_lines:
            i = i - overlap_lines

    return chunks
