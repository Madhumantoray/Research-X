"""
Embedding Service — Gemini API embeddings

Replaces the previous local sentence-transformers model (all-MiniLM-L6-v2).
The local model needed torch, which is several hundred MB resident and does not
fit a small instance; the Gemini embedding endpoint gives the same interface
(vectors in, cosine similarity out) with no local ML runtime at all.

Lazy, cached, and failure-tolerant: every method returns None instead of
raising, so the ranker degrades to its keyword order rather than breaking.
"""

import hashlib
import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.services.gemini_client import EMBED_MODEL, embed_texts_sync

logger = logging.getLogger(__name__)

# Small in-process cache: the same titles/snippets get re-embedded across the
# ranking and clustering passes, and repeat queries hit the same texts.
_CACHE_LIMIT = 512


class EmbeddingService:
    # main.py reports these on /api/metrics.
    _model = None
    _model_name = EMBED_MODEL

    def __init__(self) -> None:
        self._cache: "OrderedDict[str, List[float]]" = OrderedDict()

    # ── cache helpers ────────────────────────────────────────────────────────
    @staticmethod
    def _digest(text: str) -> str:
        return hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()

    def _cache_get(self, digest: str) -> Optional[List[float]]:
        vector = self._cache.get(digest)
        if vector is not None:
            self._cache.move_to_end(digest)
        return vector

    def _cache_put(self, digest: str, vector: List[float]) -> None:
        self._cache[digest] = vector
        self._cache.move_to_end(digest)
        while len(self._cache) > _CACHE_LIMIT:
            self._cache.popitem(last=False)

    # ── public API ───────────────────────────────────────────────────────────
    def encode(self, texts: List[str]) -> Optional[np.ndarray]:
        """
        Encode texts into an (n, d) float32 array, or None if embeddings are unavailable.
        """
        if not texts:
            return None

        safe_texts = [text if text and text.strip() else "unknown" for text in texts]
        digests = [self._digest(text) for text in safe_texts]

        missing: List[Tuple[str, str]] = [
            (digest, text)
            for digest, text in zip(digests, safe_texts)
            if self._cache_get(digest) is None
        ]

        if missing:
            unique: Dict[str, str] = {}
            for digest, text in missing:
                unique.setdefault(digest, text)

            fresh = embed_texts_sync(list(unique.values()))
            if fresh is None:
                logger.warning("Embeddings unavailable — callers will fall back")
                return None

            for digest, vector in zip(unique.keys(), fresh):
                self._cache_put(digest, vector.tolist())

            EmbeddingService._model = True  # surfaced as embedding_model_loaded

        try:
            return np.asarray([self._cache[digest] for digest in digests], dtype=np.float32)
        except KeyError as exc:  # pragma: no cover - defensive
            logger.error("Embedding cache miss after fetch: %s", exc)
            return None

    def encode_query(self, query: str) -> Optional[np.ndarray]:
        """Encode a single query string."""
        result = self.encode([query])
        if result is None or len(result) == 0:
            return None
        return result[0]

    def cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def batch_cosine_similarity(
        self, query_emb: np.ndarray, paper_embs: np.ndarray
    ) -> List[float]:
        """
        Compute cosine similarity between a query embedding and a batch of paper embeddings.
        Returns list of similarity scores in [0, 1].
        """
        try:
            query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
            paper_norms = paper_embs / (np.linalg.norm(paper_embs, axis=1, keepdims=True) + 1e-10)
            scores = paper_norms @ query_norm
            # Shift from [-1, 1] to [0, 1] for readability
            return ((scores + 1) / 2).tolist()
        except Exception as exc:
            logger.error("Batch similarity computation failed: %s", exc)
            return [0.0] * len(paper_embs)


# Singleton
embedding_service = EmbeddingService()
