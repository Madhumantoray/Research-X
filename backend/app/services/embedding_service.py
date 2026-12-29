"""
Embedding Service — Gemini API embeddings, with local vectors as the fallback

Replaces the previous local sentence-transformers model (all-MiniLM-L6-v2).
The local model needed torch, which is several hundred MB resident and does not
fit a small instance; the Gemini embedding endpoint gives the same interface
(vectors in, cosine similarity out) with no local ML runtime at all.

Gemini is not always there. The embedding model has its own free-tier quota,
separate from the text models, and when it is exhausted every call answers 429.
So the service offers two ways in:

  * encode()/encode_query()  — Gemini only; None when the API is unavailable.
  * vectors()/encode_pair()  — Gemini when it answers, otherwise a TF-IDF
    vector space fitted on the same documents.

TF-IDF is lexical rather than semantic, so it ranks worse than the embedding
model on paraphrase, but it is local, instant, free and deterministic. That is
the difference between a demo whose ranking works on camera and one that shows
nothing at all because a quota reset is hours away. The method actually used is
returned to the caller so it can be reported rather than guessed.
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

METHOD_GEMINI = "gemini-embedding-001"
METHOD_TFIDF = "tfidf-local"
METHOD_NONE = "none"


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows so a dot product is a cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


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

    # ── Gemini path ──────────────────────────────────────────────────────────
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

    # ── local fallback ───────────────────────────────────────────────────────
    @staticmethod
    def _tfidf(texts: List[str]) -> Optional[Tuple[object, np.ndarray]]:
        """Fit a TF-IDF space on the documents and return (vectorizer, matrix)."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            corpus = [text if text and text.strip() else "unknown" for text in texts]
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=4000,
                sublinear_tf=True,
            )
            matrix = vectorizer.fit_transform(corpus).toarray()
            return vectorizer, _normalise(np.asarray(matrix, dtype=np.float32))
        except Exception as exc:
            logger.error("Local TF-IDF vectors unavailable: %s", exc)
            return None

    def vectors(self, texts: List[str]) -> Tuple[Optional[np.ndarray], str]:
        """
        Document vectors for clustering, plus the method that produced them.

        Gemini when it answers, otherwise TF-IDF fitted on these documents.
        """
        if not texts:
            return None, METHOD_NONE

        gemini = self.encode(texts)
        if gemini is not None:
            return gemini, METHOD_GEMINI

        local = self._tfidf(texts)
        if local is not None:
            logger.info("Using local TF-IDF vectors for %d documents", len(texts))
            return local[1], METHOD_TFIDF
        return None, METHOD_NONE

    def encode_pair(
        self, query: str, texts: List[str]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        """
        Query vector + document matrix in one shared space, plus the method used.

        The two must come from the same space or the cosine scores are noise,
        which is why this exists instead of calling encode_query and encode
        separately at every call site.
        """
        if not texts:
            return None, None, METHOD_NONE

        query_vector = self.encode_query(query)
        if query_vector is not None:
            document_vectors = self.encode(texts)
            if document_vectors is not None:
                return query_vector, document_vectors, METHOD_GEMINI

        fitted = self._tfidf(texts)
        if fitted is None:
            return None, None, METHOD_NONE

        vectorizer, matrix = fitted
        try:
            query_matrix = vectorizer.transform([query or "unknown"]).toarray()
            query_local = _normalise(np.asarray(query_matrix, dtype=np.float32))[0]
            if not np.any(query_local):
                # No query term occurs in the candidate set: fit again with the
                # query included so the ranking still has something to say.
                refitted = self._tfidf([query or "unknown"] + list(texts))
                if refitted is None:
                    return None, None, METHOD_NONE
                vectorizer, matrix = refitted
                query_local = vectorizer.transform([query or "unknown"]).toarray()
                query_local = _normalise(np.asarray(query_local, dtype=np.float32))[0]
                matrix = matrix[1:]
        except Exception as exc:
            logger.error("Local query vector unavailable: %s", exc)
            return None, None, METHOD_NONE

        logger.info("Using local TF-IDF vectors for %d documents", len(texts))
        return query_local, matrix, METHOD_TFIDF

    # ── similarity ───────────────────────────────────────────────────────────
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
