"""Tests for the global_search pipeline: interleaving, de-duplication and pagination.

The search backend, the LLM and the embedding model are replaced with fakes, so
the tests are deterministic and run offline. They cover the part of the pipeline
that used to be untested: which candidates survive the merge, and which slice of
them becomes the page the user sees.
"""

import asyncio

import pytest

from app.services import ranking_service
from app.services.research_agent import research_agent


def result(link, title, snippet="snippet"):
    return {"link": link, "title": title, "snippet": snippet}


class FakeSearch:
    """Stand-in for langchain_community's DuckDuckGoSearchAPIWrapper."""

    #: query -> list of raw results, or an exception instance to raise
    responses: dict = {}
    calls: list = []

    def results(self, query, max_results=100):
        FakeSearch.calls.append(query)
        response = FakeSearch.responses.get(query, [])
        if isinstance(response, Exception):
            raise response
        return [dict(r) for r in response]


@pytest.fixture
def fake_search(monkeypatch):
    """Route the pipeline's DuckDuckGo wrapper to FakeSearch."""
    import langchain_community.utilities

    FakeSearch.responses = {}
    FakeSearch.calls = []
    monkeypatch.setattr(
        langchain_community.utilities, "DuckDuckGoSearchAPIWrapper", FakeSearch
    )
    return FakeSearch


@pytest.fixture
def two_languages(monkeypatch):
    """Make the multilingual query step return a fixed English/Spanish pair."""

    async def queries(topic, target_languages=None):
        return {"English": "topic", "Spanish": "tema"}

    monkeypatch.setattr(research_agent, "generate_multilingual_queries", queries)


def run_search(**kwargs):
    kwargs.setdefault("query", "topic")
    kwargs.setdefault("user_language", "English")
    return asyncio.run(research_agent.global_search(**kwargs))


def titles(papers):
    return [p["title"] for p in papers]


# --------------------------------------------------------------------------- #
# Merging results from several languages
# --------------------------------------------------------------------------- #


def test_results_are_interleaved_across_languages(fake_search, two_languages):
    """The merge alternates languages, so one language cannot fill the top of the list."""
    fake_search.responses = {
        "topic -site:wikipedia.org": [result("https://a.example/1", "EN 1"), result("https://a.example/2", "EN 2")],
        "tema -site:wikipedia.org": [result("https://b.example/1", "ES 1"), result("https://b.example/2", "ES 2")],
    }

    papers = run_search(use_ranking=False)

    assert titles(papers) == ["EN 1", "ES 1", "EN 2", "ES 2"]


def test_duplicate_links_are_collapsed_and_the_first_occurrence_is_kept(fake_search, two_languages):
    """The same paper found by two languages must appear once."""
    fake_search.responses = {
        "topic -site:wikipedia.org": [result("https://same.example/paper", "EN copy")],
        "tema -site:wikipedia.org": [result("https://same.example/paper", "ES copy"), result("https://b.example/2", "ES 2")],
    }

    papers = run_search(use_ranking=False)

    assert titles(papers) == ["EN copy", "ES 2"]
    assert len({p["link"] for p in papers}) == len(papers)


def test_each_result_carries_the_language_it_was_found_in(fake_search, two_languages):
    fake_search.responses = {
        "topic -site:wikipedia.org": [result("https://a.example/1", "EN 1")],
        "tema -site:wikipedia.org": [result("https://b.example/1", "ES 1")],
    }

    papers = run_search(use_ranking=False)

    assert {p["title"]: p["source_language"] for p in papers} == {"EN 1": "English", "ES 1": "Spanish"}


def test_one_failing_language_does_not_drop_the_others(fake_search, two_languages):
    fake_search.responses = {
        "topic -site:wikipedia.org": [result("https://a.example/1", "EN 1")],
        "tema -site:wikipedia.org": RuntimeError("search backend unavailable"),
    }

    papers = run_search(use_ranking=False)

    assert titles(papers) == ["EN 1"]


def test_no_results_at_all_returns_an_empty_list(fake_search, two_languages):
    assert run_search() == []


# --------------------------------------------------------------------------- #
# Ranking and pagination
# --------------------------------------------------------------------------- #


def five_results():
    return [result(f"https://a.example/{i}", f"P{i}") for i in range(5)]


@pytest.fixture
def reversing_ranker(monkeypatch):
    """A ranker that keeps every candidate but reverses the order, and records its input."""

    def rank(query, papers, lambda_param=0.65):
        ranker_calls["query"] = query
        ranker_calls["count"] = len(papers)
        ranker_calls["lambda_param"] = lambda_param
        return list(reversed(papers))

    ranker_calls: dict = {}
    monkeypatch.setattr(ranking_service.hybrid_ranker, "rank", rank)
    return ranker_calls


def test_page_is_sliced_from_the_ranked_set_not_from_the_search_order(fake_search, two_languages, reversing_ranker):
    """Ranking runs before pagination, so offset/limit index into the ranked list."""
    fake_search.responses = {
        "topic -site:wikipedia.org": five_results(),
        "tema -site:wikipedia.org": [],
    }

    papers = run_search(offset=1, limit=2)

    assert titles(papers) == ["P3", "P2"]


def test_the_ranker_sees_every_candidate(fake_search, two_languages, reversing_ranker):
    fake_search.responses = {
        "topic -site:wikipedia.org": five_results(),
        "tema -site:wikipedia.org": [],
    }

    run_search(offset=0, limit=2)

    assert reversing_ranker["count"] == 5
    assert reversing_ranker["query"] == "topic"


def test_lambda_param_reaches_the_ranker(fake_search, two_languages, reversing_ranker):
    fake_search.responses = {
        "topic -site:wikipedia.org": five_results(),
        "tema -site:wikipedia.org": [],
    }

    run_search(lambda_param=0.2)

    assert reversing_ranker["lambda_param"] == 0.2


def test_offset_past_the_last_candidate_returns_nothing(fake_search, two_languages, reversing_ranker):
    fake_search.responses = {
        "topic -site:wikipedia.org": five_results(),
        "tema -site:wikipedia.org": [],
    }

    assert run_search(offset=5, limit=2) == []


def test_ranking_failure_falls_back_to_the_search_order(fake_search, two_languages, monkeypatch):
    fake_search.responses = {
        "topic -site:wikipedia.org": five_results(),
        "tema -site:wikipedia.org": [],
    }

    def boom(*args, **kwargs):
        raise RuntimeError("ranking exploded")

    monkeypatch.setattr(ranking_service.hybrid_ranker, "rank", boom)

    papers = run_search(offset=0, limit=2)

    assert titles(papers) == ["P0", "P1"]


def test_ranking_can_be_switched_off_for_the_insights_endpoint(fake_search, two_languages, monkeypatch):
    """use_ranking=False must not call the ranker at all."""
    fake_search.responses = {
        "topic -site:wikipedia.org": five_results(),
        "tema -site:wikipedia.org": [],
    }

    def boom(*args, **kwargs):
        raise AssertionError("the ranker should not run when use_ranking=False")

    monkeypatch.setattr(ranking_service.hybrid_ranker, "rank", boom)

    papers = run_search(use_ranking=False, offset=0, limit=2)

    assert titles(papers) == ["P0", "P1"]
