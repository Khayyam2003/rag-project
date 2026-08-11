"""
Recursive-ish character text splitter.
Tries to break on paragraph -> sentence -> space boundaries so chunks don't
cut words/sentences in half wherever avoidable, then falls back to a hard
character cut. Keeps a fixed character overlap between consecutive chunks
so context isn't lost at chunk boundaries.
"""
from typing import List

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split_on(text: str, sep: str) -> List[str]:
    return [s for s in text.split(sep) if s != ""]


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    # Try progressively finer separators to build reasonably sized pieces.
    pieces = [text]
    for sep in SEPARATORS:
        new_pieces = []
        for p in pieces:
            if len(p) > chunk_size:
                new_pieces.extend(_split_on(p, sep))
            else:
                new_pieces.append(p)
        pieces = new_pieces

    # Greedily pack pieces into chunks of ~chunk_size with overlap.
    chunks = []
    current = ""
    for piece in pieces:
        candidate = (current + " " + piece).strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # start new chunk, carrying overlap from the end of the last chunk
            overlap = current[-chunk_overlap:] if current and chunk_overlap else ""
            current = (overlap + " " + piece).strip() if overlap else piece
            # hard-cut pieces that are themselves longer than chunk_size
            while len(current) > chunk_size:
                chunks.append(current[:chunk_size])
                current = current[chunk_size - chunk_overlap:]
    if current:
        chunks.append(current)

    return chunks


def chunk_records(records, chunk_size: int, chunk_overlap: int):
    """records: list of {"text","source","page"} -> list of chunk dicts with
    an added 'chunk_id' for stable citation references."""
    chunks = []
    counter = 0
    for rec in records:
        for piece in split_text(rec["text"], chunk_size, chunk_overlap):
            chunks.append(
                {
                    "id": f"chunk_{counter}",
                    "text": piece,
                    "source": rec["source"],
                    "page": rec.get("page"),
                }
            )
            counter += 1
    return chunks
