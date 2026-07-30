"""
Ranking Service — Semantic + Diversity-Aware

Contains:
  - SemanticRanker: sort by cosine similarity (query ↔ paper)
  - DiversityRanker: MMR (Maximal Marginal Relevance) for diverse results
  - HybridRanker: combines both — academically novel contribution

Key ML Transparency features (DEBUG_RANKING=True):
  - semantic_score  : cosine similarity between query and paper embeddings
  - diversity_score : MMR penalty (similarity to already-selected documents)
  - final_score     : λ·semantic − (1−λ)·diversity_penalty
  - confidence      : human-readable relevance tier (⭐ High / ⚠️ Medium / 🔵 Low)
  - reason          : Explainable AI sentence explaining the match
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional

from app.services.embedding_service import embedding_service
from app.core.config import settings

logger = logging.getLogger(__name__)


def _assign_confidence(score: float) -> str:
    """Map a cosine similarity score to a human-readable confidence tier."""
    if score >= 0.75:
        return "⭐ High relevance"
    elif score >= 0.50:
        return "⚠️ Medium relevance"
    else:
        return "🔵 Low relevance"


def _build_reason(score: float, diversity_penalty: float, source: str) -> str:
    """
    Generate a plain-English Explainable AI reason for why this paper was ranked here.
    This is used in the frontend 'Why this result?' tooltip.
    """
    parts = []

    if score >= 0.75:
        parts.append("high semantic similarity to your query")
    elif score >= 0.50:
        parts.append("moderate semantic similarity to your query")
    else:
        parts.append("some topical overlap with your query")

    if diversity_penalty < 0.3:
        parts.append("unique source not covered by other results")
    elif diversity_penalty < 0.6:
        parts.append("adds topical diversity to the result set")

    lang_hint = ""
    if source and source not in ("unknown", "en", "English"):
        lang_hint = f" from a non-English ({source}) source"

    reason_body = " + ".join(parts)
    return f"Matched because: {reason_body}{lang_hint}."


class SemanticRanker:
    """
    Ranks papers purely by semantic similarity to the query.
    Uses cosine similarity on sentence-transformer embeddings.
    """

    def rank(
        self,
        query: str,
        papers: List[Dict[str, Any]],
        query_embedding: Optional[np.ndarray] = None,
        paper_embeddings: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rank papers by cosine similarity to query.
        Returns papers with 'similarity_score' field added, sorted descending.
        """
        if not papers:
            return papers

        if query_embedding is None:
            query_embedding = embedding_service.encode_query(query)
        if paper_embeddings is None:
            texts = [
                f"{p.get('title', '')} {p.get('snippet', '')}" for p in papers
            ]
            paper_embeddings = embedding_service.encode(texts)

        if query_embedding is None or paper_embeddings is None:
            logger.warning("Embeddings unavailable — returning unranked results")
            for p in papers:
                p["similarity_score"] = 0.0
            return papers

        scores = embedding_service.batch_cosine_similarity(query_embedding, paper_embeddings)

        for i, paper in enumerate(papers):
            paper["similarity_score"] = round(float(scores[i]), 4)
            paper["embedding_index"] = i

        return sorted(papers, key=lambda p: p["similarity_score"], reverse=True)


class DiversityRanker:
    """
    Maximal Marginal Relevance (MMR) re-ranking.
    Balances relevance (similarity to query) with diversity (dissimilarity to already-selected papers).

    MMR(d_i) = λ · sim(d_i, q) − (1−λ) · max_j∈S sim(d_i, d_j)
    where S is the set of already selected documents.
    """

    def rank(
        self,
        query: str,
        papers: List[Dict[str, Any]],
        lambda_param: float = 0.6,
        query_embedding: Optional[np.ndarray] = None,
        paper_embeddings: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Re-rank papers using MMR.
        lambda_param: 0 = max diversity, 1 = max relevance. Default 0.6 = balanced.
        """
        if not papers:
            return papers

        n = len(papers)

        if query_embedding is None:
            query_embedding = embedding_service.encode_query(query)
        if paper_embeddings is None:
            texts = [
                f"{p.get('title', '')} {p.get('snippet', '')}" for p in papers
            ]
            paper_embeddings = embedding_service.encode(texts)

        if query_embedding is None or paper_embeddings is None:
            logger.warning("Embeddings unavailable — returning unranked results")
            return papers

        # Normalize embeddings
        q_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        p_norms = paper_embeddings / (np.linalg.norm(paper_embeddings, axis=1, keepdims=True) + 1e-10)

        # Relevance scores for all papers (shifted to [0,1])
        relevance_scores = (p_norms @ q_norm + 1) / 2

        # Track per-paper diversity penalty for transparency
        diversity_penalties = np.zeros(n)

        selected_indices = []
        remaining_indices = list(range(n))

        while remaining_indices:
            if not selected_indices:
                best_idx = remaining_indices[int(np.argmax(relevance_scores[remaining_indices]))]
                diversity_penalties[best_idx] = 0.0
            else:
                selected_embs = p_norms[selected_indices]
                mmr_scores = []
                penalties = []
                for idx in remaining_indices:
                    sim_to_selected = float(np.max(p_norms[idx] @ selected_embs.T))
                    penalties.append(sim_to_selected)
                    mmr = lambda_param * relevance_scores[idx] - (1 - lambda_param) * sim_to_selected
                    mmr_scores.append(mmr)
                best_local = int(np.argmax(mmr_scores))
                best_idx = remaining_indices[best_local]
                diversity_penalties[best_idx] = round(float(penalties[best_local]), 4)

            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)

        ranked = []
        for rank_pos, idx in enumerate(selected_indices):
            p = papers[idx].copy()
            p["mmr_rank"] = rank_pos + 1
            p["similarity_score"] = round(float(relevance_scores[idx]), 4)
            p["_diversity_penalty"] = round(float(diversity_penalties[idx]), 4)
            ranked.append(p)

        return ranked


class HybridRanker:
    """
    Combines semantic relevance ranking with diversity-aware MMR.
    This is the key ML contribution of Research-X.

    Mathematical Formula:
      Score = λ · Sim(q, d) − (1 − λ) · Div(d, S)

      Where:
      - Sim(q, d) = cosine similarity between query and document embedding
      - Div(d, S) = max similarity to already-selected documents (MMR penalty)
      - λ = lambda_param (default 0.65 — relevance-leaning but diversity-conscious)

    Transparency fields added to each paper (when DEBUG_RANKING=True):
      - semantic_score   : raw cosine similarity [0, 1]
      - diversity_score  : diversity penalty from MMR [0, 1]
      - final_score      : λ·semantic − (1−λ)·diversity_penalty
      - confidence       : "⭐ High relevance" / "⚠️ Medium relevance" / "🔵 Low relevance"
      - reason           : plain-English explanation of why this paper was ranked here
    """

    def __init__(self):
        self.diversity_ranker = DiversityRanker()

    def rank(
        self,
        query: str,
        papers: List[Dict[str, Any]],
        lambda_param: float = 0.65,
    ) -> List[Dict[str, Any]]:
        """Full hybrid ranking pipeline with full ML transparency."""
        if not papers:
            return papers

        logger.info(f"HybridRanker: ranking {len(papers)} papers for query='{query[:50]}'")

        # Compute embeddings once for efficiency
        query_emb = embedding_service.encode_query(query)
        texts = [f"{p.get('title', '')} {p.get('snippet', '')}" for p in papers]
        paper_embs = embedding_service.encode(texts)

        ranked = self.diversity_ranker.rank(
            query=query,
            papers=papers,
            lambda_param=lambda_param,
            query_embedding=query_emb,
            paper_embeddings=paper_embs,
        )

        # Attach full ML transparency metadata to each paper
        for paper in ranked:
            semantic = paper.get("similarity_score", 0.0)
            diversity_penalty = paper.get("_diversity_penalty", 0.0)
            final = round(lambda_param * semantic - (1 - lambda_param) * diversity_penalty, 4)
            source_lang = paper.get("source_language", "unknown")

            if settings.DEBUG_RANKING:
                paper["semantic_score"] = semantic
                paper["diversity_score"] = diversity_penalty
                paper["final_score"] = final
                paper["confidence"] = _assign_confidence(semantic)
                paper["reason"] = _build_reason(semantic, diversity_penalty, source_lang)

            # Always log top-paper scores for examiner-facing logs
            if paper.get("mmr_rank") == 1:
                logger.info(
                    "HybridRanker top result | title='%s' | semantic=%.4f | diversity_penalty=%.4f | final=%.4f | confidence=%s",
                    paper.get("title", "")[:60],
                    semantic,
                    diversity_penalty,
                    final,
                    _assign_confidence(semantic),
                )

        logger.info(
            "HybridRanker complete. Total ranked: %d | Top semantic: %.4f",
            len(ranked),
            ranked[0].get("semantic_score", ranked[0].get("similarity_score", 0)) if ranked else 0,
        )
        return ranked


# Singletons
semantic_ranker = SemanticRanker()
diversity_ranker = DiversityRanker()
hybrid_ranker = HybridRanker()
