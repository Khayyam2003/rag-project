"""
Document ingestion loaders.
Each loader returns a list of dicts: {"text": str, "source": str, "page": int|None}
so that page-level citations are possible for PDFs.
"""
import os
from pypdf import PdfReader
from docx import Document as DocxDocument


def load_pdf(path: str):
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({"text": text, "source": os.path.basename(path), "page": i + 1})
    return pages


def load_docx(path: str):
    doc = DocxDocument(path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if not full_text.strip():
        return []
    return [{"text": full_text, "source": os.path.basename(path), "page": None}]


def load_txt(path: str):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    if not text.strip():
        return []
    return [{"text": text, "source": os.path.basename(path), "page": None}]


LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
    ".md": load_txt,
}


def load_documents(data_dir: str):
    """Walk data_dir and load every supported file. Returns a flat list of
    {"text", "source", "page"} records (one per page for PDFs, one per file
    for everything else)."""
    records = []
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for fname in sorted(os.listdir(data_dir)):
        ext = os.path.splitext(fname)[1].lower()
        loader = LOADERS.get(ext)
        if loader is None:
            continue
        fpath = os.path.join(data_dir, fname)
        try:
            records.extend(loader(fpath))
        except Exception as e:
            print(f"[WARN] Failed to load {fname}: {e}")
    return records
