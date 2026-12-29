"""Tests for the ranking pipeline: SemanticRanker, DiversityRanker and HybridRanker.

Embeddings are passed in as fixed numpy arrays, so the tests are deterministic
and do not download or load the sentence-transformers model.
"""

import numpy as np
import pytest

from app.services import ranking_service
from app.services.ranking_service import (
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    CONFIDENCE_MEDIUM,
    DiversityRanker,
    HybridRanker,
    SemanticRanker,
    _assign_confidence_tiers,
    _build_reason,
    label_relevance,
)

# Query points along the x axis.
QUERY = np.array([1.0, 0.0])

# A is the best match, B is a near-duplicate of A, C is orthogonal to the query.
PAPER_VECTORS = np.array(
    [
        [1.0, 0.0],    # A: cosine 1.00 with the query
        [0.99, 0.14],  # B: cosine ~0.99 with the query, ~0.99 with A
        [0.0, 1.0],    # C: cosine 0.00 with the query
    ]
)


def make_papers():
    return [
        {"title": "A", "snippet": "paper a"},
        {"title": "B", "snippet": "paper b"},
        {"title": "C", "snippet": "paper c"},
    ]


def titles(papers):
    return [p["title"] for p in papers]


@pytest.fixture
def fixed_embeddings(monkeypatch):
    """Serve the fixed vectors from the embedding service singleton."""

    def use():
        monkeypatch.setattr(
            ranking_service.embedding_service, "encode_query", lambda query: QUERY
        )
        monkeypatch.setattr(
            ranking_service.embedding_service, "encode", lambda texts: PAPER_VECTORS
        )

    return use


# --------------------------------------------------------------------------- #
# DiversityRanker
# --------------------------------------------------------------------------- #


def test_diversity_ranker_returns_empty_for_no_papers():
    assert DiversityRanker().rank("q", [], query_embedding=QUERY, paper_embeddings=PAPER_VECTORS) == []


def test_lambda_one_reproduces_pure_relevance_order():
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=1.0,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    assert titles(ranked) == ["A", "B", "C"]


def test_lambda_half_pushes_the_near_duplicate_down():
    """B is almost the same document as A, so the diversity term should demote it."""
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=0.5,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    assert titles(ranked) == ["A", "C", "B"]


@pytest.mark.parametrize("lambda_param", [0.0, 0.5, 1.0])
def test_first_result_is_always_the_most_relevant_paper(lambda_param):
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=lambda_param,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    assert titles(ranked)[0] == "A"
    assert ranked[0]["_diversity_penalty"] == 0.0


def test_every_paper_is_ranked_exactly_once():
    ranked = DiversityRanker().rank(
        "query", make_papers(), query_embedding=QUERY, paper_embeddings=PAPER_VECTORS
    )
    assert titles(ranked) == ["A", "C", "B"]
    assert [p["mmr_rank"] for p in ranked] == [1, 2, 3]


def test_similarity_scores_are_shifted_cosine_similarities():
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=1.0,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    scores = {p["title"]: p["similarity_score"] for p in ranked}
    assert scores["A"] == pytest.approx(1.0, abs=1e-4)
    assert scores["B"] == pytest.approx(0.995, abs=1e-3)
    assert scores["C"] == pytest.approx(0.5, abs=1e-4)
    assert all(0.0 <= s <= 1.0 for s in scores.values())


def test_diversity_penalty_records_similarity_to_the_best_selected_paper():
    ranked = DiversityRanker().rank(
        "query", make_papers(), lambda_param=1.0,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    penalties = {p["title"]: p["_diversity_penalty"] for p in ranked}
    assert penalties["A"] == 0.0
    assert penalties["B"] == pytest.approx(0.99, abs=1e-2)   # B is a near-duplicate of A
    assert penalties["C"] == pytest.approx(0.14, abs=1e-2)   # C only overlaps with B


def test_input_papers_are_not_mutated():
    papers = make_papers()
    DiversityRanker().rank(
        "query", papers, query_embedding=QUERY, paper_embeddings=PAPER_VECTORS
    )
    assert papers == make_papers()
    assert all("mmr_rank" not in p for p in papers)


def test_papers_are_returned_unchanged_when_no_vectors_are_available(monkeypatch):
    monkeypatch.setattr(ranking_service.embedding_service, "encode_query", lambda q: None)
    monkeypatch.setattr(ranking_service.embedding_service, "encode", lambda texts: None)
    monkeypatch.setattr(ranking_service.embedding_service, "_tfidf", lambda texts: None)

    papers = make_papers()
    ranked = DiversityRanker().rank("query", papers)
    assert ranked == papers
    assert all("mmr_rank" not in p for p in ranked)


def test_local_vectors_rank_when_the_embedding_api_is_unavailable(monkeypatch):
    """Gemini down is not ranking down: the local TF-IDF space still scores and orders."""
    pytest.importorskip("sklearn")
    monkeypatch.setattr(ranking_service.embedding_service, "encode_query", lambda q: None)
    monkeypatch.setattr(ranking_service.embedding_service, "encode", lambda texts: None)

    ranked = HybridRanker().rank("paper a", make_papers(), lambda_param=0.65)
    assert all(p.get("vector_method") == "tfidf-local" for p in ranked)
    assert all("similarity_score" in p for p in ranked)


def test_embeddings_are_used_when_not_supplied(fixed_embeddings):
    fixed_embeddings()
    ranker = DiversityRanker()
    with_service = ranker.rank("query", make_papers(), lambda_param=0.5)
    with_explicit = ranker.rank(
        "query", make_papers(), lambda_param=0.5,
        query_embedding=QUERY, paper_embeddings=PAPER_VECTORS,
    )
    assert titles(with_service) == titles(with_explicit) == ["A", "C", "B"]


# --------------------------------------------------------------------------- #
# SemanticRanker
# --------------------------------------------------------------------------- #


def test_semantic_ranker_sorts_by_similarity():
    ranked = SemanticRanker().rank(
        "query", make_papers(), query_embedding=QUERY, paper_embeddings=PAPER_VECTORS
    )
    assert titles(ranked) == ["A", "B", "C"]
    assert ranked[0]["similarity_score"] == pytest.approx(1.0, abs=1e-4)
    assert [p["embedding_index"] for p in ranked] == [0, 1, 2]


def test_semantic_ranker_keeps_embedding_index_with_its_paper():
    """embedding_index points at the row of the input matrix, not the rank position."""
    papers = [make_papers()[2], make_papers()[0], make_papers()[1]]  # C, A, B
    embeddings = PAPER_VECTORS[[2, 0, 1]]
    ranked = SemanticRanker().rank(
        "query", papers, query_embedding=QUERY, paper_embeddings=embeddings
    )
    assert [(p["title"], p["embedding_index"]) for p in ranked] == [
        ("A", 1),
        ("B", 2),
        ("C", 0),
    ]


def test_semantic_ranker_returns_empty_for_no_papers():
    assert SemanticRanker().rank("query", []) == []


def test_semantic_ranker_scores_zero_when_no_vectors_are_available(monkeypatch):
    monkeypatch.setattr(ranking_service.embedding_service, "encode_query", lambda q: None)
    monkeypatch.setattr(ranking_service.embedding_service, "encode", lambda texts: None)
    monkeypatch.setattr(ranking_service.embedding_service, "_tfidf", lambda texts: None)

    ranked = SemanticRanker().rank("query", make_papers())
    assert titles(ranked) == ["A", "B", "C"]
    assert all(p["similarity_score"] == 0.0 for p in ranked)


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "scores,expected",
    [
        # A spread of distinct scores: strongest third High, weakest third Low.
        (
            [0.99, 0.96, 0.93, 0.90, 0.87, 0.84],
            [
                CONFIDENCE_HIGH,
                CONFIDENCE_HIGH,
                CONFIDENCE_MEDIUM,
                CONFIDENCE_MEDIUM,
                CONFIDENCE_LOW,
                CONFIDENCE_LOW,
            ],
        ),
        # A single result is neither best nor worst of anything.
        ([0.93], [CONFIDENCE_MEDIUM]),
        # Identical scores are a tie: no paper is more relevant than another.
        ([0.93, 0.93, 0.93], [CONFIDENCE_MEDIUM] * 3),
    ],
)
def test_confidence_tiers_are_relative_to_the_result_set(scores, expected):
    assert _assign_confidence_tiers(scores) == expected


def test_a_narrow_score_band_still_produces_different_tiers():
    """Gemini cosines sit in a tight band; absolute cut-offs called them all one tier."""
    scores = [0.9377, 0.9344, 0.9331, 0.9315, 0.9299, 0.9274, 0.9191]
    tiers = _assign_confidence_tiers(scores)
    assert len(set(tiers)) == 3
    assert tiers[0] == CONFIDENCE_HIGH
    assert tiers[-1] == CONFIDENCE_LOW


def test_no_score_band_can_make_the_whole_set_one_tier():
    """Whatever the embedding model returns, the top and bottom differ."""
    for scores in ([0.2, 0.15, 0.1], [0.99, 0.985, 0.98, 0.97], [0.75, 0.5, 0.25]):
        tiers = _assign_confidence_tiers(scores)
        assert tiers[0] == CONFIDENCE_HIGH
        assert tiers[-1] == CONFIDENCE_LOW


def test_build_reason_mentions_similarity_and_diversity():
    reason = _build_reason(0.9, 0.1, "en")
    assert reason.startswith("Matched because:")
    assert "0.90" in reason
    assert "unique source" in reason
    assert "non-English" not in reason


def test_build_reason_is_relative_when_the_result_set_is_known():
    strongest = _build_reason(0.99, 0.8, "en", percentile=1.0)
    weakest = _build_reason(0.91, 0.8, "en", percentile=0.02)
    assert "one of the strongest matches in this result set" in strongest
    assert "top third" in strongest
    assert "one of the weaker matches in this result set" in weakest
    assert "bottom third" in weakest


def test_build_reason_flags_a_non_english_source():
    reason = _build_reason(0.3, 0.7, "Spanish", percentile=0.1)
    assert "one of the weaker matches" in reason
    assert "non-English (Spanish) source" in reason


# --------------------------------------------------------------------------- #
# HybridRanker
# --------------------------------------------------------------------------- #


def test_hybrid_ranker_attaches_transparency_fields(fixed_embeddings, monkeypatch):
    fixed_embeddings()
    monkeypatch.setattr(ranking_service.settings, "DEBUG_RANKING", True)

    ranked = HybridRanker().rank("query", make_papers(), lambda_param=0.5)

    assert titles(ranked) == ["A", "C", "B"]
    for paper in ranked:
        assert paper["semantic_score"] == paper["similarity_score"]
        expected_final = round(
            0.5 * paper["semantic_score"] - (1 - 0.5) * paper["diversity_score"], 4
        )
        assert paper["final_score"] == expected_final


def test_label_relevance_uses_the_whole_page(fixed_embeddings, monkeypatch):
    fixed_embeddings()
    monkeypatch.setattr(ranking_service.settings, "DEBUG_RANKING", True)

    page = label_relevance(HybridRanker().rank("query", make_papers(), lambda_param=0.5))

    # MMR order is A (best match), C (weak, but unlike A), B (near-duplicate of A).
    tiers = {p["title"]: p["confidence"] for p in page}
    assert tiers == {"A": CONFIDENCE_HIGH, "C": CONFIDENCE_LOW, "B": CONFIDENCE_MEDIUM}
    for paper in page:
        assert paper["reason"].startswith("Matched because:")
        assert any(
            phrase in paper["reason"]
            for phrase in ("this result set", "middle-of-the-set match")
        )


def test_label_relevance_leaves_an_unranked_page_unlabelled():
    """No scores means the ranker never ran; a tier would be a made-up claim."""
    page = [{"title": "A"}, {"title": "B"}]
    assert label_relevance(page) == [{"title": "A"}, {"title": "B"}]


def test_label_relevance_does_not_make_every_card_the_same():
    page = [
        {"title": f"paper {i}", "semantic_score": 0.94 - i * 0.001, "diversity_score": 0.8}
        for i in range(10)
    ]
    label_relevance(page)
    assert len({p["confidence"] for p in page}) == 3
    assert page[0]["confidence"] == CONFIDENCE_HIGH
    assert page[-1]["confidence"] == CONFIDENCE_LOW


def test_hybrid_ranker_hides_transparency_fields_when_debug_is_off(fixed_embeddings, monkeypatch):
    fixed_embeddings()
    monkeypatch.setattr(ranking_service.settings, "DEBUG_RANKING", False)

    ranked = HybridRanker().rank("query", make_papers())

    for paper in ranked:
        assert "confidence" not in paper
        assert "reason" not in paper
        assert "final_score" not in paper
        assert paper["mmr_rank"] >= 1


def test_hybrid_ranker_respects_lambda_param(fixed_embeddings):
    fixed_embeddings()
    ranker = HybridRanker()
    relevance_only = ranker.rank("query", make_papers(), lambda_param=1.0)
    balanced = ranker.rank("query", make_papers(), lambda_param=0.5)

    assert titles(relevance_only) == ["A", "B", "C"]
    assert titles(balanced) == ["A", "C", "B"]


def test_hybrid_ranker_does_not_mutate_input_papers(fixed_embeddings):
    fixed_embeddings()
    papers = make_papers()
    HybridRanker().rank("query", papers)
    assert papers == make_papers()


def test_hybrid_ranker_returns_empty_for_no_papers():
    assert HybridRanker().rank("query", []) == []
