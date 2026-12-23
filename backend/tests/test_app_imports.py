"""Smoke tests: the backend has to import from a clean install of the declared requirements.

`app.main` pulls in every router, and the routers pull in the research agent,
which builds its DuckDuckGo tool at import time. A package that the code uses but
`requirements.txt` does not list only fails here: langchain-community expects the
`ddgs` package, and without it the app raised ImportError on startup.
"""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "app.core.config",
        "app.services.cache_service",
        "app.services.ranking_service",
        "app.services.research_agent",
        "app.routers.search",
        "app.routers.research",
        "app.routers.insights",
        "app.main",
    ],
)
def test_module_imports(module):
    assert importlib.import_module(module) is not None


def test_the_search_route_is_registered():
    from app.main import app

    paths = set(app.openapi()["paths"])
    assert "/api/search/" in paths
    assert "/api/metrics" in paths
