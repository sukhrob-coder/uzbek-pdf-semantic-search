"""Lazily loaded model singletons: bge-m3 (bi-encoder) and bge-reranker-v2-m3 (cross-encoder)."""

import hashlib
import logging
import threading

import numpy as np
from django.conf import settings

from .text import fts_body, stem, words

log = logging.getLogger(__name__)

EMBED_BATCH = 16
MAX_SEQ_LEN = 512  # chunks are ~700 chars (~200-250 tokens), so 512 is plenty

_embed_lock = threading.Lock()
_rerank_lock = threading.Lock()
_embedder = None
_reranker = None
state = {"embedder": "not_loaded", "reranker": "not_loaded"}


def _cached_first(load):
    """Load from the local model cache without touching the network; download only if missing.

    Without this, every start sends HEAD requests to huggingface.co and stalls on retries when
    the server is offline, although the models are already on disk.
    """
    try:
        return load(True)
    except OSError:
        log.info("Model not in local cache, downloading")
        return load(False)


class FakeEmbedder:
    """Hashing bag-of-stems embedder for tests: deterministic and needs no model download."""

    dim = 256

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, t in enumerate(texts):
            for w in words(fts_body(t)):
                h = int(hashlib.md5(stem(w).encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class ModelEmbedder:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer

        # bge-m3 ships only pytorch_model.bin; without use_safetensors=False, transformers also
        # downloads a ~2.2 GB safetensors conversion in the background on first start.
        self.model = _cached_first(
            lambda local: SentenceTransformer(
                name, device="cpu", local_files_only=local, model_kwargs={"use_safetensors": False}
            )
        )
        self.model.max_seq_length = MAX_SEQ_LEN

    def encode(self, texts):
        vecs = self.model.encode(list(texts), batch_size=EMBED_BATCH, normalize_embeddings=True, convert_to_numpy=True)
        return vecs.astype(np.float32)


class Reranker:
    """Cross-encoder that scores (query, passage) pairs jointly; returns sigmoid(logit) in [0, 1]."""

    def __init__(self, name):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = _cached_first(lambda local: AutoTokenizer.from_pretrained(name, local_files_only=local))
        self.model = _cached_first(
            lambda local: AutoModelForSequenceClassification.from_pretrained(name, local_files_only=local)
        ).eval()

    def score(self, query, passages, batch_size=8):
        scores = []
        with self.torch.inference_mode():
            for i in range(0, len(passages), batch_size):
                batch = passages[i : i + batch_size]
                enc = self.tok(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=MAX_SEQ_LEN,
                    return_tensors="pt",
                )
                logits = self.model(**enc).logits.view(-1).float()
                scores.extend(self.torch.sigmoid(logits).tolist())
        return np.array(scores, dtype=np.float32)


def get_embedder():
    global _embedder
    if _embedder is None:
        with _embed_lock:
            if _embedder is None:
                if settings.EMBEDDER_BACKEND == "fake":
                    _embedder = FakeEmbedder()
                else:
                    state["embedder"] = "loading"
                    log.info("Loading embedding model %s", settings.EMBED_MODEL)
                    _embedder = ModelEmbedder(settings.EMBED_MODEL)
                state["embedder"] = "ready"
    return _embedder


def get_reranker(wait: bool = True):
    """Return the reranker, or None when disabled (or when using the fake backend).

    With wait=False (the search path) it never blocks: while the model is still being
    downloaded/loaded it returns None and search falls back to cosine ranking.
    """
    global _reranker
    if not settings.RERANK_ENABLED or settings.EMBEDDER_BACKEND == "fake":
        state["reranker"] = "disabled"
        return None
    if _reranker is None and wait:
        with _rerank_lock:
            if _reranker is None:
                state["reranker"] = "loading"
                log.info("Loading reranker model %s", settings.RERANK_MODEL)
                _reranker = Reranker(settings.RERANK_MODEL)
                state["reranker"] = "ready"
    return _reranker


def warm_up():
    """Load both models in the background at startup so the first search isn't slow."""
    try:
        get_embedder()
    except Exception:
        log.exception("Embedding model failed to load")
        state["embedder"] = "error"
        return
    try:
        get_reranker()
    except Exception:
        log.exception("Reranker failed to load; search continues with cosine ranking")
        state["reranker"] = "error"
