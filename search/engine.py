"""Hybrid retrieval + cross-encoder reranking.

1. Dense: cosine similarity between the bge-m3 query vector and every chunk vector
   (exact brute force over an in-memory matrix; a few thousand chunks take ~1 ms).
2. Lexical: SQLite FTS5 BM25 on stem prefixes, to catch exact terms, numbers and names
   that the dense model may rank too low.
3. The union of both candidate sets is rescored by bge-reranker-v2-m3, and the final
   similarity is a blend of reranker probability and cosine (see `blend`).
"""

import html
import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from django.db import connection

from . import embeddings
from .models import Chunk, Document
from .text import fts_query, normalize, query_terms, stem, words

log = logging.getLogger(__name__)

TOP_K = 10
DENSE_CANDIDATES = 40
LEXICAL_CANDIDATES = 20
RERANK_WEIGHT = 0.7  # final = 0.7 * reranker + 0.3 * cosine
CACHE_SIZE = 128  # repeated queries (paging back, sharing a link) are answered instantly


@dataclass
class Result:
    chunk_id: int
    document_id: int
    document: str
    page: int
    text: str
    snippet_html: str
    score: float  # 0..1, shown as a percentage
    cosine: float
    rerank: float | None


class _Index:
    """In-memory matrix of all chunk embeddings of ready documents."""

    def __init__(self):
        self.lock = threading.Lock()
        self.dirty = True
        self.ids = np.zeros(0, dtype=np.int64)
        self.matrix = np.zeros((0, 0), dtype=np.float32)
        self.pos = {}

    def ensure(self):
        with self.lock:
            if not self.dirty:
                return
            rows = Chunk.objects.filter(document__status=Document.Status.READY).values_list("id", "embedding")
            ids, vecs = [], []
            for cid, blob in rows.iterator(chunk_size=2000):
                ids.append(cid)
                vecs.append(np.frombuffer(blob, dtype=np.float32))
            self.ids = np.array(ids, dtype=np.int64)
            self.matrix = np.vstack(vecs) if vecs else np.zeros((0, 0), dtype=np.float32)
            self.pos = {cid: i for i, cid in enumerate(ids)}
            self.dirty = False
            log.info("Search index rebuilt: %s chunks", len(ids))


_index = _Index()


_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()


def invalidate():
    """Mark the in-memory index stale (after a document is indexed or deleted)."""
    _index.dirty = True
    with _cache_lock:
        _cache.clear()


def blend(rerank: float | None, cosine: float) -> float:
    """Final similarity in [0, 1].

    The reranker probability is the most accurate relevance signal but is close to
    binary (most passages get ~0 or ~1). Mixing in 30% cosine keeps scores graded and
    still meaningful when the reranker is unsure. Without a reranker, cosine alone.
    """
    cos = max(cosine, 0.0)
    if rerank is None:
        return cos
    return RERANK_WEIGHT * rerank + (1 - RERANK_WEIGHT) * cos


def _lexical_candidates(norm_query, limit):
    q = fts_query(norm_query)
    if not q:
        return []
    with connection.cursor() as cur:
        cur.execute(
            "SELECT f.rowid FROM search_chunk_fts f "
            "JOIN search_chunk c ON c.id = f.rowid "
            "JOIN search_document d ON d.id = c.document_id "
            "WHERE search_chunk_fts MATCH %s AND d.status = %s "
            "ORDER BY bm25(search_chunk_fts) LIMIT %s",
            [q, Document.Status.READY, limit],
        )
        return [r[0] for r in cur.fetchall()]


def highlight(text: str, norm_query: str) -> str:
    """HTML-escape the passage and wrap words sharing a stem with a query term in <mark>."""
    stems = {stem(t.replace("'", "")) for t in query_terms(norm_query) if len(t) >= 3}
    if not stems:
        return html.escape(text)

    def repl(m):
        word = m.group(0)
        key = stem("".join(words(normalize(word))).replace("'", ""))
        esc = html.escape(word)
        return f"<mark>{esc}</mark>" if key in stems else esc

    out, last = [], 0
    for m in re.finditer(r"[\w'ʻʼ’‘`]+", text):
        out.append(html.escape(text[last : m.start()]))
        out.append(repl(m))
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def search(query: str, top_k: int = TOP_K, lexical: bool = True, rerank: bool = True) -> list[Result]:
    """Top-k passages for a query. `lexical`/`rerank` switch stages off for the evaluation ablation."""
    norm_q = normalize(query)
    if not norm_q:
        return []
    _index.ensure()
    if len(_index.ids) == 0:
        return []

    reranker = embeddings.get_reranker(wait=False) if rerank else None
    key = (norm_q, top_k, lexical, reranker is not None)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return list(_cache[key])

    qvec = embeddings.get_embedder().encode([norm_q])[0]
    cos_all = _index.matrix @ qvec  # vectors are L2-normalized, so dot product == cosine

    n_dense = min(DENSE_CANDIDATES, len(cos_all))
    dense_idx = np.argpartition(-cos_all, n_dense - 1)[:n_dense]
    cand = [int(_index.ids[i]) for i in dense_idx]
    for cid in _lexical_candidates(norm_q, LEXICAL_CANDIDATES) if lexical else []:
        if cid in _index.pos and cid not in cand:
            cand.append(cid)

    chunks = Chunk.objects.select_related("document").in_bulk(cand)
    cand = [c for c in cand if c in chunks]  # a document may have been deleted meanwhile
    cosines = np.array([cos_all[_index.pos[c]] for c in cand], dtype=np.float32)

    reranks = reranker.score(norm_q, [chunks[c].norm_text for c in cand]) if reranker else None

    results = []
    for i, cid in enumerate(cand):
        ch = chunks[cid]
        r = float(reranks[i]) if reranks is not None else None
        results.append(
            Result(
                chunk_id=cid,
                document_id=ch.document_id,
                document=ch.document.name,
                page=ch.page,
                text=ch.text,
                snippet_html=highlight(ch.text, norm_q),
                score=blend(r, float(cosines[i])),
                cosine=float(cosines[i]),
                rerank=r,
            )
        )
    results.sort(key=lambda r: r.score, reverse=True)
    results = results[:top_k]
    with _cache_lock:
        _cache[key] = results
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    return list(results)
