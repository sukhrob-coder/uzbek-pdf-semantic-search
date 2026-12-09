"""Background indexing: PDF -> pages -> chunks -> embeddings -> SQLite (+ FTS5).

A single worker thread inside the web process handles one document at a time, so
we don't need Celery/Redis and the models are shared with the search path.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from django.db import close_old_connections, connection, transaction

from . import embeddings, engine
from .extract import iter_pages, page_count
from .models import Chunk, Document
from .text import chunk_page, embedding_text, fts_body

log = logging.getLogger(__name__)

_executor = None
_start_lock = threading.Lock()


class Cancelled(Exception):
    """The document was deleted while it was being indexed."""


def start():
    """Start the worker, preload models and re-queue documents interrupted by a restart."""
    global _executor
    with _start_lock:
        if _executor is not None:
            return
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexer")
    threading.Thread(target=embeddings.warm_up, name="warm-up", daemon=True).start()
    unfinished = Document.objects.exclude(status__in=[Document.Status.READY, Document.Status.ERROR])
    # A restart interrupted these; show them as queued again (not "processing") until their turn.
    unfinished.update(status=Document.Status.PENDING, pages_done=0, chunks_count=0)
    for doc_id in unfinished.order_by("created").values_list("id", flat=True):
        enqueue(doc_id)


def enqueue(doc_id):
    if _executor is None:
        start()
    _executor.submit(_run, doc_id)


def _run(doc_id):
    close_old_connections()
    try:
        index_document(doc_id)
    except Cancelled:
        log.info("Document %s was deleted during indexing", doc_id)
    except Exception as exc:
        log.exception("Indexing failed for document %s", doc_id)
        Document.objects.filter(pk=doc_id).update(status=Document.Status.ERROR, error=str(exc)[:500])
    finally:
        close_old_connections()


def _update(doc_id, **fields):
    if not Document.objects.filter(pk=doc_id).update(**fields):
        raise Cancelled()


def _save_batch(doc_id, batch):
    """Embed and store a batch of (page, text, norm_text) tuples in one transaction."""
    vecs = embeddings.get_embedder().encode([b[2] for b in batch])
    with transaction.atomic():
        if not Document.objects.filter(pk=doc_id).exists():
            raise Cancelled()
        objs = Chunk.objects.bulk_create(
            Chunk(document_id=doc_id, page=p, text=t, norm_text=n, embedding=v.astype(np.float32).tobytes())
            for (p, t, n), v in zip(batch, vecs, strict=True)
        )
        with connection.cursor() as cur:
            cur.executemany(
                "INSERT INTO search_chunk_fts(rowid, body) VALUES (%s, %s)",
                [(o.pk, fts_body(o.norm_text)) for o in objs],
            )


def index_document(doc_id, batch_size=embeddings.EMBED_BATCH):
    doc = Document.objects.get(pk=doc_id)
    path = doc.file.path
    # Start from scratch (e.g. if a previous run was interrupted halfway).
    Chunk.objects.filter(document_id=doc_id).delete()
    total = page_count(path)
    _update(
        doc_id,
        status=Document.Status.PROCESSING,
        pages_total=total,
        pages_done=0,
        ocr_pages=0,
        chunks_count=0,
        error="",
    )

    embeddings.get_embedder()  # block here (not mid-document) while the model loads
    batch, n_chunks, n_ocr, heading = [], 0, 0, None
    for page_no, raw, used_ocr in iter_pages(path):
        n_ocr += used_ocr
        pieces, heading = chunk_page(raw, heading)
        for piece, head in pieces:
            batch.append((page_no, piece, embedding_text(piece, head)))
        if len(batch) >= batch_size:
            _save_batch(doc_id, batch)
            n_chunks += len(batch)
            batch = []
        # Progress is reported per page; pages in the pending batch are almost done.
        _update(doc_id, pages_done=page_no, ocr_pages=n_ocr, chunks_count=n_chunks + len(batch))
    if batch:
        _save_batch(doc_id, batch)
        n_chunks += len(batch)

    if n_chunks == 0:
        _update(
            doc_id,
            status=Document.Status.ERROR,
            chunks_count=0,
            error="Hujjatdan matn ajratib bo'lmadi (bo'sh yoki o'qib bo'lmaydigan PDF).",
        )
        return
    _update(doc_id, status=Document.Status.READY, pages_done=total, chunks_count=n_chunks)
    engine.invalidate()
    log.info("Indexed document %s: %s pages, %s chunks, %s OCR pages", doc_id, total, n_chunks, n_ocr)
