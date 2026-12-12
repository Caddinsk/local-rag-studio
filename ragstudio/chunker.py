"""Heading- and line-aware text & code chunker with configurable window size and overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


@dataclass
class TextChunk:
    chunk_index: int
    content: str
    start_line: int
    end_line: int
    section: str = ""


def chunk_text(text: str, max_chars: int = 800, overlap_lines: int = 2) -> List[TextChunk]:
    """Splits text into overlapping line-bounded chunks while preserving exact line ranges and Markdown section headings."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not any(ln.strip() for ln in lines):
        return []

    chunks: List[TextChunk] = []
    n = len(lines)
    i = 0
    idx = 0
    current_heading = ""

    while i < n:
        while i < n and not lines[i].strip():
            i += 1
        if i >= n:
            break

        start = i
        buf: List[str] = []
        char_count = 0
        chunk_heading = current_heading

        while i < n:
            line = lines[i]
            hm = HEADING_RE.match(line.strip())
            if hm:
                if buf and char_count >= max_chars // 3:
                    break
                current_heading = hm.group(2).strip()
                chunk_heading = current_heading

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
                    section=chunk_heading,
                )
            )
            idx += 1

        if i < n and overlap_lines > 0 and (i - start) > overlap_lines:
            i = i - overlap_lines

    return chunks
