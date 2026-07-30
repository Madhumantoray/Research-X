"""
Embedding Service — Sentence Transformers
Uses all-MiniLM-L6-v2 for fast, lightweight semantic embeddings.
Lazy-loaded on first call. Singleton pattern for efficiency.
"""

import logging
import numpy as np
from typing import List, Optional

logger = logging.getLogger(__name__)


class EmbeddingService:
    _model = None
    _model_name = "all-MiniLM-L6-v2"

    def _load_model(self):
        """Lazy-load the model only when first used."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading embedding model: {self._model_name}")
                EmbeddingService._model = SentenceTransformer(self._model_name)
                logger.info("Embedding model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load embedding model: {e}")
                EmbeddingService._model = None
        return self._model

    def encode(self, texts: List[str]) -> Optional[np.ndarray]:
        """
        Encode a list of texts into embedding vectors.
        Returns numpy array of shape (n_texts, embedding_dim) or None on failure.
        """
        model = self._load_model()
        if model is None:
            return None
        try:
            # Filter empty strings
            safe_texts = [t if t and t.strip() else "unknown" for t in texts]
            embeddings = model.encode(safe_texts, convert_to_numpy=True, show_progress_bar=False)
            return embeddings
        except Exception as e:
            logger.error(f"Encoding failed: {e}")
            return None

    def encode_query(self, query: str) -> Optional[np.ndarray]:
        """Encode a single query string."""
        result = self.encode([query])
        return result[0] if result is not None else None

    def cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def batch_cosine_similarity(self, query_emb: np.ndarray, paper_embs: np.ndarray) -> List[float]:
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
        except Exception as e:
            logger.error(f"Batch similarity computation failed: {e}")
            return [0.0] * len(paper_embs)


# Singleton
embedding_service = EmbeddingService()
