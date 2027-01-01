"""The research and translation endpoints' input rules.

The query and the language both end up inside a prompt, and /translate-url
fetches the URL it is handed, so the rules live in the request model.
"""

import pytest
from pydantic import ValidationError

from app.routers.research import (
    MAX_TARGET_LANGUAGE_CHARS,
    MAX_URL_CHARS,
    ResearchRequest,
    TranslationRequest,
)
from app.routers.search import MAX_QUERY_CHARS


def test_a_normal_request_is_kept_as_sent():
    request = ResearchRequest(query="graph neural networks")

    assert request.query == "graph neural networks"
    assert request.target_language == "Spanish"


@pytest.mark.parametrize("query", ["", "x" * (MAX_QUERY_CHARS + 1)])
def test_the_query_has_to_be_a_query(query):
    with pytest.raises(ValidationError):
        ResearchRequest(query=query)


@pytest.mark.parametrize("language", ["", "x" * (MAX_TARGET_LANGUAGE_CHARS + 1)])
def test_the_target_language_is_a_language_name(language):
    with pytest.raises(ValidationError):
        TranslationRequest(url="https://arxiv.org/abs/2401.00001", target_language=language)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://example.com/paper.pdf",
        "not a url",
        "http://",
        "http://localhost:8000/api/metrics",
        "http://localhost./",
        "http://127.0.0.1/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://0.0.0.0/",
        "https://" + "a" * MAX_URL_CHARS + ".com/",
    ],
)
def test_an_address_the_server_should_not_fetch_is_refused(url):
    with pytest.raises(ValidationError):
        TranslationRequest(url=url)


@pytest.mark.parametrize(
    "url",
    [
        "https://arxiv.org/abs/2401.00001",
        "http://export.arxiv.org/api/query?search_query=all:graph",
        "https://example.com/a/long/path?with=query#fragment",
    ],
)
def test_a_public_page_is_accepted(url):
    assert TranslationRequest(url=url).url == url


def test_a_url_at_the_length_limit_is_accepted():
    url = "https://example.com/" + "a" * (MAX_URL_CHARS - len("https://example.com/"))
    assert len(url) == MAX_URL_CHARS
    assert TranslationRequest(url=url).url == url
