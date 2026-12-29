"""
Ranking Service — Semantic + Diversity-Aware

Contains:
  - SemanticRanker: sort by cosine similarity (query ↔ paper)
  - DiversityRanker: MMR (Maximal Marginal Relevance) for diverse results
  - HybridRanker: combines both — academically novel contribution

Key ML Transparency features (DEBUG_RANKING=True):
  - semantic_score  : cosine similarity between query and paper embeddings, shifted to [0,1]
  - diversity_score : MMR penalty (similarity to already-selected documents)
  - final_score     : λ·semantic − (1−λ)·diversity_penalty
  - confidence      : relevance tier (⭐ High / ⚠️ Medium / 🔵 Low), relative to the
                      result set the reader is looking at (see label_relevance)
  - reason          : Explainable AI sentence explaining the match

Vectors come from Gemini embeddings when the embedding API answers, and from a
local TF-IDF space fitted on the same candidates when it does not (see
embedding_service). Both give a cosine similarity, so the ranker, the MMR
penalty and the tiers are the same computation either way; the papers carry the
method used in `vector_method` so a result set never claims a measurement it
did not make.

The confidence tier is assigned per page, not per score. A fixed cut-off cannot
work here: raw scores depend on the embedding model and on how the search
engines phrased their titles, so the same threshold labels a whole result set
the same way (all "Low" when the model returns short, unrelated matches, all
"High" when it returns near-duplicates). Comparing each paper with the rest of
its own result set keeps the tier meaningful, and leaves the MMR ranking — the
part that actually orders the page — untouched.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional

from app.services.embedding_service import embedding_service
from app.core.config import settings

logger = logging.getLogger(__name__)


CONFIDENCE_HIGH = "⭐ High relevance"
CONFIDENCE_MEDIUM = "⚠️ Medium relevance"
CONFIDENCE_LOW = "🔵 Low relevance"

# Tiers are cut on the percentile of a paper's semantic score inside its own
# result set: the strongest third reads High, the middle third Medium, the
# weakest third Low. See the module docstring for why not a fixed score.
HIGH_TIER_PERCENTILE = 2.0 / 3.0
MEDIUM_TIER_PERCENTILE = 1.0 / 3.0

# Scores are rounded to four decimals before they reach here, so anything
# closer than this is a tie and must land in the same tier.
_TIE_EPSILON = 1e-9


def _percentile_ranks(scores: List[float]) -> List[float]:
    """
    Midrank percentile of each score inside the set: the share of the set that
    scores at or below it. Ties share one percentile, so papers with equal
    scores always get equal tiers.
    """
    n = len(scores)
    if n == 0:
        return []
    if n == 1:
        # A single result is neither the best nor the worst of anything; the
        # middle tier is the only honest answer.
        return [0.5]

    percentiles = []
    for score in scores:
        below = sum(1 for other in scores if other < score - _TIE_EPSILON)
        equal = sum(1 for other in scores if abs(other - score) <= _TIE_EPSILON)
        percentiles.append((below + 0.5 * equal) / n)
    return percentiles


def _tier_for_percentile(percentile: float) -> str:
    if percentile >= HIGH_TIER_PERCENTILE:
        return CONFIDENCE_HIGH
    if percentile >= MEDIUM_TIER_PERCENTILE:
        return CONFIDENCE_MEDIUM
    return CONFIDENCE_LOW


def _assign_confidence_tiers(scores: List[float]) -> List[str]:
    """Relevance tier per paper, each judged against the rest of the same set."""
    return [_tier_for_percentile(p) for p in _percentile_ranks(scores)]


def _build_reason(
    score: float,
    diversity_penalty: float,
    source: str,
    percentile: Optional[float] = None,
) -> str:
    """
    Generate a plain-English Explainable AI reason for why this paper was ranked here.
    This is used in the frontend 'Why this result?' tooltip.

    The similarity phrase compares the paper with the rest of its result set, the
    same comparison the confidence tier uses. It deliberately says nothing about
    the paper's position in the list: HMDR promotes papers for being unlike the
    ones already picked, so the strongest match is not always the first card and
    a first card is not always the strongest match.
    """
    parts = []

    if percentile is None:
        parts.append(f"semantic similarity {score:.2f} to your query")
    elif percentile >= HIGH_TIER_PERCENTILE:
        parts.append(f"one of the strongest matches in this result set ({score:.2f}, top third)")
    elif percentile >= MEDIUM_TIER_PERCENTILE:
        parts.append(f"a middle-of-the-set match ({score:.2f}, middle third)")
    else:
        parts.append(f"one of the weaker matches in this result set ({score:.2f}, bottom third)")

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

        texts = [f"{p.get('title', '')} {p.get('snippet', '')}" for p in papers]
        method = "provided"
        if query_embedding is None or paper_embeddings is None:
            query_embedding, paper_embeddings, method = embedding_service.encode_pair(query, texts)

        if query_embedding is None or paper_embeddings is None:
            logger.warning("Embeddings unavailable — returning unranked results")
            for p in papers:
                p["similarity_score"] = 0.0
            return papers

        scores = embedding_service.batch_cosine_similarity(query_embedding, paper_embeddings)

        for i, paper in enumerate(papers):
            paper["similarity_score"] = round(float(scores[i]), 4)
            paper["embedding_index"] = i
            paper["vector_method"] = method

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

        texts = [f"{p.get('title', '')} {p.get('snippet', '')}" for p in papers]
        method = "provided"
        if query_embedding is None or paper_embeddings is None:
            query_embedding, paper_embeddings, method = embedding_service.encode_pair(query, texts)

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
            p["vector_method"] = method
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
      - semantic_score   : shifted cosine similarity [0, 1]
      - diversity_score  : diversity penalty from MMR [0, 1]
      - final_score      : λ·semantic − (1−λ)·diversity_penalty

    The relevance tier (confidence) and its plain-English reason are not set
    here: they compare a paper with the other papers on the same page, so they
    are added by label_relevance once the page has been paginated.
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

        # One vector space for the query and the documents: Gemini embeddings
        # when the API answers, local TF-IDF vectors when it does not.
        texts = [f"{p.get('title', '')} {p.get('snippet', '')}" for p in papers]
        query_emb, paper_embs, method = embedding_service.encode_pair(query, texts)
        logger.info(
            "Ranking vectors: %s | %d candidates | lambda=%.2f", method, len(papers), lambda_param
        )

        ranked = self.diversity_ranker.rank(
            query=query,
            papers=papers,
            lambda_param=lambda_param,
            query_embedding=query_emb,
            paper_embeddings=paper_embs,
        )

        # Attach the numeric transparency fields. Only papers the ranker actually
        # scored get them: when embeddings are unavailable the MMR order is not a
        # ranking at all, and reporting 0.0 would read as "perfectly irrelevant"
        # rather than "not measured".
        scored = 0
        for paper in ranked:
            if "similarity_score" not in paper:
                continue
            scored += 1
            paper["vector_method"] = method
            semantic = paper["similarity_score"]
            diversity_penalty = paper.get("_diversity_penalty", 0.0)
            final = round(lambda_param * semantic - (1 - lambda_param) * diversity_penalty, 4)

            if settings.DEBUG_RANKING:
                paper["semantic_score"] = semantic
                paper["diversity_score"] = diversity_penalty
                paper["final_score"] = final

            # Always log top-paper scores for examiner-facing logs
            if paper.get("mmr_rank") == 1:
                logger.info(
                    "HybridRanker top result | title='%s' | semantic=%.4f | diversity_penalty=%.4f | final=%.4f",
                    paper.get("title", "")[:60],
                    semantic,
                    diversity_penalty,
                    final,
                )

        if scored == 0:
            logger.warning(
                "HybridRanker: no vectors available — %d candidates left in search-engine order, "
                "no similarity scores and no relevance tiers",
                len(ranked),
            )

        logger.info(
            "HybridRanker complete. Total ranked: %d | Top semantic: %.4f",
            len(ranked),
            ranked[0].get("semantic_score", ranked[0].get("similarity_score", 0)) if ranked else 0,
        )
        return ranked


def label_relevance(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Add the relevance tier and the plain-English reason to one page of results.

    Tiers compare each paper with the other papers on the same page, so the
    labels describe the result set the reader is actually looking at. A page
    the ranker never scored gets no tier at all: "Low relevance" on an
    unranked list would be a claim about a measurement that did not happen.
    """
    if not papers:
        return papers

    if any(p.get("semantic_score") is None for p in papers):
        logger.warning(
            "Relevance labelling skipped: %d of %d results carry no semantic score "
            "(ranking did not run)",
            sum(1 for p in papers if p.get("semantic_score") is None),
            len(papers),
        )
        return papers

    scores = [float(p["semantic_score"]) for p in papers]
    percentiles = _percentile_ranks(scores)
    total = len(papers)

    for position, (paper, score, percentile) in enumerate(
        zip(papers, scores, percentiles), start=1
    ):
        paper["confidence"] = _tier_for_percentile(percentile)
        paper["reason"] = _build_reason(
            score,
            float(paper.get("diversity_score") or 0.0),
            paper.get("source_language", "unknown"),
            percentile=percentile,
        )

    tiers = [p["confidence"] for p in papers]
    logger.info(
        "Relevance tiers | %d results | High=%d Medium=%d Low=%d | top=%.4f bottom=%.4f",
        total,
        tiers.count(CONFIDENCE_HIGH),
        tiers.count(CONFIDENCE_MEDIUM),
        tiers.count(CONFIDENCE_LOW),
        max(scores),
        min(scores),
    )
    return papers


# Singletons
semantic_ranker = SemanticRanker()
diversity_ranker = DiversityRanker()
hybrid_ranker = HybridRanker()
