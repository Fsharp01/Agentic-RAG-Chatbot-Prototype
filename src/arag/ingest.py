"""Offline ingestion: 10-K PDFs -> section-aware chunks -> BGE-M3 dense+sparse -> Qdrant.

Run with: make ingest (or python -m arag.ingest)
"""

import re
import time
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from arag.config import settings

RAW_DIR = Path("data/raw")

COMPANY = re.compile(r"(Inc\.?|Corporation|Corp\.?|Company|Ltd\.?|LLC|plc)$", re.IGNORECASE)
FY_END = re.compile(r"fiscal year ended\s+([A-Z][a-z]+ \d{1,2}, \d{4})", re.IGNORECASE)

# print-to-PDF artifacts: headers, timestamps, URLs, page footers
NOISE = re.compile(
    r"^(?:\S+ )?\d{4}\. ?\d{2}\. ?\d{2}\.?,? \d{2}:\d{2}$"
    r"|^(?:[a-z]+-\d{8}|10-K)$"
    r"|^https?://\S+$"
    r"|^Page \d+ of \d+$",
    re.IGNORECASE,
)
ITEM = re.compile(r"^item\s+(\d{1,2}[a-c]?)[.:]?\s+(.+)$", re.IGNORECASE)
MIN_SECTION_CHARS = 300  # drops cover page and table-of-contents remnants


def normalize(text: str) -> str:
    """NFKC folds PDF ligatures (ﬁ -> fi) and non-breaking spaces that break text matching."""
    return unicodedata.normalize("NFKC", text)


def _table_text(table, fallback_header: str) -> str:
    """Render a detected table as header-labeled rows."""
    names = [n.strip() for n in (table.header.names or []) if n and n.strip()]
    header = " | ".join(names) if table.header.external and len(names) >= 2 else fallback_header
    lines = []
    for row in table.extract():
        cells = [str(c).strip() for c in row if c and str(c).strip() not in ("$", "%")]
        if len(cells) >= 2:
            lines.append(" | ".join(cells))
    if not lines:
        return ""
    return f"[table | columns: {header}]\n" + "\n".join(lines)


def _page_text(page) -> str:
    """Full page text plus structured renderings of detected tables (append, never drop)."""
    text = normalize(page.get_text())
    tables = page.find_tables().tables
    if not tables:
        return text
    year_line = next(
        (ln for ln in text.splitlines() if len(re.findall(r"\b(?:19|20)\d{2}\b", ln)) >= 2),
        "",
    )
    rendered = [_table_text(t, year_line) for t in tables]
    return text + "\n" + "\n".join(r for r in rendered if r)


def parse_cover(pdf_path: Path) -> dict[str, Any]:
    """Read filing metadata from the standardized 10-K cover page."""
    with pymupdf.open(pdf_path) as doc:
        text = normalize(doc[0].get_text())
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    fy_end = FY_END.search(text)
    company = next((line for line in lines if COMPANY.search(line)), None)
    symbol_at = next((i for i, line in enumerate(lines) if "trading symbol" in line.lower()), 0)
    ticker = next(
        (line for line in lines[symbol_at:] if line != "OR" and re.fullmatch(r"[A-Z]{1,5}", line)),
        None,
    )
    if not (fy_end and company and ticker):
        raise ValueError(f"{pdf_path.name}: could not parse 10-K cover page")

    period_end = datetime.strptime(fy_end.group(1), "%B %d, %Y").date()
    return {
        "file": pdf_path.name,
        "company": company.rstrip(".,"),
        "ticker": ticker,
        "fiscal_year": period_end.year,
        "period_end": period_end.isoformat(),
    }


def discover_corpus() -> list[dict[str, Any]]:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDFs found in {RAW_DIR}/")
    corpus = [parse_cover(p) for p in pdfs]
    for m in corpus:
        print(f"{m['file']}: {m['company']} ({m['ticker']}) FY{m['fiscal_year']}")
    return corpus


def extract_sections(pdf_path: Path) -> list[dict[str, Any]]:
    """Split a 10-K into sections along 'Item N.' headings."""
    sections: list[dict[str, Any]] = []
    current = {"item": "COVER", "title": "Cover", "page": 1, "lines": []}

    with pymupdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, start=1):
            for raw in _page_text(page).splitlines():
                line = raw.strip()
                if not line or NOISE.match(line):
                    continue
                m = ITEM.match(line)
                # real heading: heading-length line, not a TOC entry (those end in a page number)
                if m and len(line) <= 100 and not re.search(r"\d\s*$", line):
                    sections.append(current)
                    item, title = m.group(1).upper(), m.group(2).strip()
                    current = {"item": f"Item {item}", "title": title, "page": page_no, "lines": []}
                else:
                    current["lines"].append(line)
    sections.append(current)

    for s in sections:
        s["text"] = "\n".join(s.pop("lines"))
    return [s for s in sections if len(s["text"]) >= MIN_SECTION_CHARS]


def build_chunks() -> list[dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    chunks = []
    for meta in discover_corpus():
        for section in extract_sections(RAW_DIR / meta["file"]):
            for text in splitter.split_text(section["text"]):
                chunks.append(
                    {
                        "text": text,
                        "company": meta["company"],
                        "ticker": meta["ticker"],
                        "fiscal_year": meta["fiscal_year"],
                        "period_end": meta["period_end"],
                        "section": section["item"],
                        "section_title": section["title"],
                        "page": section["page"],
                        "source": meta["file"],
                    }
                )
        print(f"{meta['ticker']}: {len(chunks)} chunks total so far")
    return chunks


def embed(texts: list[str]) -> tuple[list[list[float]], list[dict[str, float]]]:
    from FlagEmbedding import BGEM3FlagModel  # deferred: heavy import

    from arag.retrieval import embedder_path

    model = BGEM3FlagModel(embedder_path(download=True), normalize_embeddings=True)
    out = model.encode(texts, batch_size=8, return_dense=True, return_sparse=True)
    return out["dense_vecs"].tolist(), out["lexical_weights"]


def upsert(chunks: list[dict[str, Any]], dense: list, sparse: list) -> None:
    client = QdrantClient(path=settings.qdrant_path)
    if client.collection_exists(settings.qdrant_collection):
        client.delete_collection(settings.qdrant_collection)
    dense_params = models.VectorParams(size=settings.embedding_dim, distance=models.Distance.COSINE)
    client.create_collection(
        settings.qdrant_collection,
        vectors_config={"dense": dense_params},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['source']}:{i}")),
            vector={
                "dense": dense[i],
                "sparse": models.SparseVector(
                    indices=[int(t) for t in sparse[i]],
                    values=[float(v) for v in sparse[i].values()],
                ),
            },
            payload=c,
        )
        for i, c in enumerate(chunks)
    ]
    for i in range(0, len(points), 64):
        client.upsert(settings.qdrant_collection, points[i : i + 64])
    print(f"upserted {len(points)} points into '{settings.qdrant_collection}'")


def main() -> None:
    start = time.time()
    chunks = build_chunks()
    dense, sparse = embed([c["text"] for c in chunks])
    upsert(chunks, dense, sparse)
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
