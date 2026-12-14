"""Split pages into citation-sized chunks without crossing a page boundary.

Page-bounded chunks keep a citation honest: the page number on a chunk is the
page the text was extracted from, not an estimate after a sliding window.
A window breaks on lines. A character overlap used to cut a posting in half,
and the truncated copy was summed again with the full line.
"""

from __future__ import annotations

import re

from fin_doc_analyst.schemas import Chunk
from fin_doc_analyst.textutil import find_money

_HEADING = re.compile(r"^section:\s*(.+)$", re.I)


def is_heading(line: str) -> str | None:
    match = _HEADING.match(line.strip())
    if not match:
        return None
    title = re.sub(r"\s+", " ", match.group(1)).strip()
    return title[:80] or None


def _split_on_spaces(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split one line that is itself longer than the window.

    Whole-line overlap repeats an identical sentence, which a sum counts once.
    The tail of a space-split window is a different string. When that tail
    holds a currency amount, the next piece would add the same fee again, so
    the repeated region is dropped.
    """
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            breakpoint = text.rfind(" ", start, end)
            if breakpoint > start + max_chars // 2:
                end = breakpoint
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        if find_money(text[next_start:end]):
            next_start = end
        start = max(next_start, start + 1)
    return pieces


def _overlap_tail(lines: list[str], overlap: int) -> list[str]:
    """Whole lines from the end of a window, within the overlap budget."""
    kept: list[str] = []
    size = 0
    for line in reversed(lines):
        extra = len(line) if not kept else len(line) + 1
        if extra > overlap or (kept and size + extra > overlap):
            break
        kept.append(line)
        size += extra
    kept.reverse()
    return kept


def split_text(text: str, max_chars: int = 700, overlap: int = 80) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        return _split_on_spaces(text, max_chars, overlap)

    pieces: list[str] = []
    current: list[str] = []
    for line in lines:
        if len(line) > max_chars:
            if current:
                pieces.append("\n".join(current))
                current = []
            pieces.extend(_split_on_spaces(line, max_chars, overlap))
            continue
        if current and len("\n".join(current)) + 1 + len(line) > max_chars:
            pieces.append("\n".join(current))
            current = _overlap_tail(current, overlap)
            if current and len("\n".join(current)) + 1 + len(line) > max_chars:
                current = []
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_pages(
    doc_id: str,
    doc_name: str,
    pages: list[tuple[int, str]],
    max_chars: int = 700,
    overlap: int = 80,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for page_number, text in pages:
        section = "Body"
        blocks: list[tuple[str, list[str]]] = []
        current: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            heading = is_heading(line)
            if heading:
                if current:
                    blocks.append((section, current))
                    current = []
                section = heading
                continue
            current.append(line)
        if current:
            blocks.append((section, current))
        if not blocks and text.strip():
            blocks = [("Body", [text.strip()])]
        for block_section, lines in blocks:
            for piece in split_text("\n".join(lines), max_chars=max_chars, overlap=overlap):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}:{page_number}:{index}",
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page=page_number,
                        section=block_section,
                        text=piece,
                    )
                )
                index += 1
    return chunks
