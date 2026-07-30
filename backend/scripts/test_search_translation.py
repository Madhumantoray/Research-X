"""
Test: Conditional translation behavior in search router.

This test verifies that:
- Papers with original_language different from preferred_language
  have their title and abstract translated (mocked)
- Papers already in preferred_language remain unchanged
- None / empty abstracts are handled safely

This test does NOT call external APIs.
"""

import sys
import os
import asyncio

# Make sure 'app' package is importable when running this script directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.routers import search as search_module
from app.routers.search import SearchRequest, search_papers_endpoint

async def mock_search_papers(query, limit, offset):
    return {
        "papers": [
            {
                "id": "paper-de-1",
                "title": "Ursprünglicher deutscher Titel",
                "abstract": "Originaldeutscher Abstract",
                "original_language": "de",
                "source": "semantic_scholar",
                "url": "http://example.org/paper1"
            },
            {
                "id": "paper-en-1",
                "title": "Original English Title",
                "abstract": "Original English abstract",
                "original_language": "en",
                "source": "semantic_scholar",
                "url": "http://example.org/paper2"
            },
            {
                "id": "paper-unknown-1",
                "title": "Untitled",
                "abstract": None,
                "original_language": None,
                "source": "semantic_scholar",
                "url": None
            }
        ],
        "rate_limited": False
    }

async def run_test():
    # Patch the search service used by the router
    search_module.search_papers = mock_search_papers

    req = SearchRequest(query="nuclear energy", preferred_language="en", limit=3, offset=0)
    from fastapi import Request
    scope = {"type": "http", "method": "POST", "client": ("127.0.0.1", 8000)}
    dummy_request = Request(scope)
    resp = await search_papers_endpoint(req, http_request=dummy_request)

    # Resp is a Pydantic model; get a dict representation (support pydantic v1 and v2)
    if hasattr(resp, "model_dump"):
        data = resp.model_dump()
    elif hasattr(resp, "dict"):
        data = resp.dict()
    else:
        raise RuntimeError("Unable to serialize response model")

    papers = data.get("papers", [])

    # Paper 0: original_language = 'de' -> should be translated to 'en'
    p0 = papers[0]
    assert p0["original_language"] == "de"
    assert isinstance(p0["title"], str) and p0["title"].startswith("[translated to en]"), "Title was not translated"
    assert isinstance(p0["abstract"], str) and p0["abstract"].startswith("[translated to en]"), "Abstract was not translated"

    # Paper 1: original_language = 'en' -> should remain unchanged
    p1 = papers[1]
    assert p1["original_language"] == "en"
    assert p1["title"] == "Original English Title"
    assert p1["abstract"] == "Original English abstract"

    # Paper 2: original_language = None -> no translation should be applied
    p2 = papers[2]
    assert p2["original_language"] is None
    assert p2["title"] == "Untitled"
    assert p2["abstract"] is None

    print("TEST PASSED: Conditional translation behavior works as expected")

if __name__ == "__main__":
    asyncio.run(run_test())
