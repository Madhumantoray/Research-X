import httpx
import logging
from typing import List, Dict, Any
from app.core.config import settings

logger = logging.getLogger(__name__)

BASE_URL = "https://api.semanticscholar.org/graph/v1"

async def search_papers(query: str, limit: int = 10, offset: int = 0) -> Dict[str, Any]:
    """
    Query Semantic Scholar Search API and return normalized results with rate-limit info.

    Returns:
      {"papers": [...], "rate_limited": bool}

    Note: NEVER returns mocked data. On errors or rate limits, returns empty list.
    """
    url = f"{BASE_URL}/paper/search"
    params = {
        "query": query,
        "limit": limit,
        "offset": offset,
        # request authors and language when available
        "fields": "paperId,title,abstract,authors,year,url,language"
    }

    headers = {"x-api-key": settings.SEMANTIC_SCHOLAR_API_KEY} if settings.SEMANTIC_SCHOLAR_API_KEY else {}

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, params=params, headers=headers)

            if resp.status_code == 429:
                logger.warning("Semantic Scholar rate limited (429) for query=%s", query)
                return {"papers": [], "rate_limited": True}

            if resp.status_code != 200:
                logger.error("Semantic Scholar returned non-200 status %s for query=%s", resp.status_code, query)
                return {"papers": [], "rate_limited": False}

            data = resp.json()
            papers: List[Dict[str, Any]] = []

            for item in data.get("data", []):
                authors = []
                for a in item.get("authors", []):
                    if isinstance(a, dict):
                        name = a.get("name") or a.get("authorName")
                        if name:
                            authors.append(name)
                    elif isinstance(a, str):
                        authors.append(a)

                paper = {
                    "id": item.get("paperId") or item.get("paper_id"),
                    "title": item.get("title"),
                    "authors": authors,
                    "abstract": item.get("abstract"),
                    "year": item.get("year"),
                    "url": item.get("url"),
                    "original_language": item.get("language") or None,
                    "source": "semantic_scholar"
                }
                papers.append(paper)

            return {"papers": papers, "rate_limited": False}

    except httpx.RequestError as e:
        logger.error("Network error querying Semantic Scholar: %s", e)
        return {"papers": [], "rate_limited": False}
    except Exception as e:
        logger.exception("Unexpected error querying Semantic Scholar: %s", e)
        return {"papers": [], "rate_limited": False}
