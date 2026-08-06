"""Grounded capability corpus, built from the PUBLISHED site copy.

The assistant is allowed to say what Realtime Data has built only from text that
is already public on realtimedata.ai. That makes the site the single source of
truth: change the site, the assistant changes with it, and there is no second
marketing document to drift. Nothing is authored here.

Retrieval is lexical (BM25). It is deliberately dependency-free and CPU-only so
the 4090 stays entirely for generation; the Retriever interface is small enough
that an embedding-backed one can replace it without touching callers.
"""

from __future__ import annotations

import html
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

SITE_DIR = os.getenv("ASK_SITE_DIR", "/mnt/projects/dev/realtimedata-site/public")
SITE_PAGES = [p.strip() for p in os.getenv(
    "ASK_SITE_PAGES", "index.html,apostles.html,partners.html"
).split(",") if p.strip()]

_TAG = re.compile(r"<[^>]+>")
_DROP_BLOCKS = re.compile(r"<(script|style|svg|head)\b.*?</\1>", re.S | re.I)
_WS = re.compile(r"\s+")
_HEADING = re.compile(r"<h([1-4])\b[^>]*>(.*?)</h\1>", re.S | re.I)
_WORD = re.compile(r"[a-z0-9]+")


def _strip(fragment: str) -> str:
    txt = _DROP_BLOCKS.sub(" ", fragment)
    txt = _TAG.sub(" ", txt)
    txt = html.unescape(txt)
    return _WS.sub(" ", txt).strip()


@dataclass(frozen=True)
class Chunk:
    doc: str
    heading: str
    text: str

    @property
    def cite(self) -> str:
        page = "/" if self.doc == "index.html" else "/" + self.doc.replace(".html", "")
        return f"{page}#{self.heading}" if self.heading else page


def _stem(w: str) -> str:
    """Fold the plural away. Nothing more ambitious than that.

    Without this, a query and the chunk that answers it miss each other on a
    single letter. "agent run procedure" scored 1 matched term against "Agents
    that carry the procedure": "procedure" hit, "agents" did not equal "agent",
    and the coverage gate needed 2, so the retriever returned nothing and the
    visitor was told the published site does not cover it. It does cover it.

    Deliberately not a real stemmer. It runs over both the index and the query,
    so the only property that matters is that it is the same function on both
    sides; correctness as linguistics is not the bar, and an aggressive stemmer
    would collide unrelated words in a corpus this small.
    """
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _tokens(s: str) -> List[str]:
    return [_stem(w) for w in _WORD.findall(s.lower())]


def build_chunks(site_dir: str = SITE_DIR, pages: Iterable[str] = SITE_PAGES) -> List[Chunk]:
    """Split each page on headings. Idempotent and pure: same files, same chunks."""
    chunks: List[Chunk] = []
    for page in pages:
        path = os.path.join(site_dir, page)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        raw = _DROP_BLOCKS.sub(" ", raw)
        marks = [(m.start(), _strip(m.group(2))) for m in _HEADING.finditer(raw)]
        if not marks:
            body = _strip(raw)
            if body:
                chunks.append(Chunk(page, "", body))
            continue
        for i, (pos, heading) in enumerate(marks):
            end = marks[i + 1][0] if i + 1 < len(marks) else len(raw)
            body = _strip(raw[pos:end])
            if len(body) < 40:
                continue
            chunks.append(Chunk(page, heading, body))
    return chunks


class Retriever:
    """BM25 over the site chunks. Empty corpus is a valid, honest state."""

    K1 = 1.5
    B = 0.75

    def __init__(self, chunks: Optional[List[Chunk]] = None):
        self.chunks: List[Chunk] = chunks if chunks is not None else build_chunks()
        self._toks: List[List[str]] = [_tokens(f"{c.heading} {c.text}") for c in self.chunks]
        self._tf: List[Counter] = [Counter(t) for t in self._toks]
        self._len: List[int] = [len(t) for t in self._toks]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter = Counter()
        for t in self._toks:
            df.update(set(t))
        n = max(1, len(self.chunks))
        self._idf: Dict[str, float] = {
            w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()
        }

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int = 3, min_term_coverage: float = 0.34) -> List[Chunk]:
        """BM25 ranking, gated on how much of the query a chunk actually contains.

        The gate is term coverage rather than a score threshold because BM25
        scores are not comparable across corpus sizes: an absolute cut off that
        looks sane on the live site silently returns nothing on a small one.
        Coverage answers the question that actually matters, which is whether
        this chunk is about the thing that was asked.
        """
        q = _tokens(query)
        if not q or not self.chunks:
            return []
        distinct = set(q)
        need = max(1, math.ceil(len(distinct) * min_term_coverage))
        scored = []
        for i, tf in enumerate(self._tf):
            dl = self._len[i] or 1
            s = 0.0
            matched = 0
            for w in distinct:
                f = tf.get(w)
                if not f:
                    continue
                matched += 1
                idf = self._idf.get(w, 0.0)
                s += idf * (f * (self.K1 + 1)) / (
                    f + self.K1 * (1 - self.B + self.B * dl / (self._avg or 1))
                )
            if matched >= need:
                scored.append((s, i))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [self.chunks[i] for _s, i in scored[:k]]


_retriever: Optional[Retriever] = None


def retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def reload_corpus() -> int:
    """Rebuild from disk after a site edit. Returns chunk count."""
    global _retriever
    _retriever = Retriever()
    return len(_retriever)
