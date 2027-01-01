"""The insights and suggest endpoints' input rules.

Both models hand their query to the academic sources and to the LLM, so the
bound lives in the request model exactly as it does for search: a limit that is
not in the model is not enforced anywhere.
"""

import pytest
from pydantic import ValidationError

from app.routers.insights import InsightRequest, SuggestRequest
from app.routers.search import MAX_QUERY_CHARS

MODELS = [InsightRequest, SuggestRequest]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("query", ["", "x" * (MAX_QUERY_CHARS + 1)])
def test_the_query_has_to_be_a_query(model, query):
    with pytest.raises(ValidationError):
        model(query=query)


@pytest.mark.parametrize("model", MODELS)
def test_a_query_exactly_at_the_limit_is_accepted(model):
    assert len(model(query="x" * MAX_QUERY_CHARS).query) == MAX_QUERY_CHARS


@pytest.mark.parametrize("model", MODELS)
def test_a_normal_query_is_kept_as_sent(model):
    assert model(query="graph neural networks").query == "graph neural networks"
