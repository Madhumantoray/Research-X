"""The search endpoint's input rules.

The request model is the only place these bounds exist, so the tests exercise it
directly: a limit that is not in the model is not enforced anywhere.
"""

import pytest
from pydantic import ValidationError

from app.routers.search import MAX_QUERY_CHARS, SearchRequest


def test_defaults_are_unchanged():
    request = SearchRequest(query="graph neural networks")

    assert request.preferred_language == "en"
    assert request.limit == 10
    assert request.offset == 0
    assert request.lambda_param == 0.65


@pytest.mark.parametrize("limit", [0, -1, 51, 10_000])
def test_limit_has_to_be_a_page_of_results(limit):
    with pytest.raises(ValidationError):
        SearchRequest(query="topic", limit=limit)


@pytest.mark.parametrize("offset", [-1, 10_001])
def test_offset_cannot_be_negative_or_unbounded(offset):
    with pytest.raises(ValidationError):
        SearchRequest(query="topic", offset=offset)


@pytest.mark.parametrize("lambda_param", [-0.1, 1.5, 2])
def test_lambda_param_is_a_weight_between_zero_and_one(lambda_param):
    with pytest.raises(ValidationError):
        SearchRequest(query="topic", lambda_param=lambda_param)


def test_the_ends_of_the_lambda_range_are_allowed():
    assert SearchRequest(query="topic", lambda_param=0.0).lambda_param == 0.0
    assert SearchRequest(query="topic", lambda_param=1.0).lambda_param == 1.0


@pytest.mark.parametrize("query", ["", "x" * (MAX_QUERY_CHARS + 1)])
def test_the_query_has_to_be_a_query(query):
    with pytest.raises(ValidationError):
        SearchRequest(query=query)


def test_a_query_exactly_at_the_limit_is_accepted():
    assert len(SearchRequest(query="x" * MAX_QUERY_CHARS).query) == MAX_QUERY_CHARS
