"""
Academic search — arXiv, OpenAlex and Crossref public APIs.

Replaces DuckDuckGo scraping (langchain's DuckDuckGoSearchAPIWrapper). All three
APIs are free, need no key or account, and answer reliably from a datacenter IP,
which scraping does not. They also return papers rather than web pages, which is
what this project is for.

Coverage matters for a multilingual tool: arXiv indexes English metadata, while
OpenAlex and Crossref carry works in their original language, so a Spanish or
Chinese query still finds real papers there.

Every function is failure-tolerant: a slow or rate-limited source contributes no
results instead of breaking the pipeline.
"""

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

ARXIV_URL = "https://export.arxiv.org/api/query"
OPENALEX_URL = "https://api.openalex.org/works"
CROSSREF_URL = "https://api.crossref.org/works"
ATOM = "{http://www.w3.org/2005/Atom}"

REQUEST_TIMEOUT = 12.0

# Crossref and OpenAlex ask that callers identify themselves; this is a polite-pool
# contact, not a credential, and it is what keeps the rate limits generous.
CONTACT_MAILTO = "raymadhumanto@gmail.com"

USER_AGENT = f"research-x/2.0 (mailto:{CONTACT_MAILTO})"

TAG_RE = re.compile(r"<[^>]+>")


def _clean(text: Optional[str], limit: int = 600) -> str:
    if not text:
        return ""
    text = TAG_RE.sub(" ", text)
    return " ".join(text.split())[:limit]


def _paper(title: str, snippet: str, link: str, source: str) -> Dict[str, Any]:
    return {
        "title": (title or "").strip(),
        "snippet": (snippet or "").strip(),
        "link": link,
        "source": source,
    }


def _abstract_from_inverted_index(index: Optional[Dict[str, List[int]]]) -> str:
    """OpenAlex ships abstracts as {word: [positions]}; rebuild the sentence."""
    if not index:
        return ""
    positioned = []
    for word, positions in index.items():
        for position in positions:
            positioned.append((position, word))
    positioned.sort()
    return " ".join(word for _, word in positioned)


async def search_arxiv(
    client: httpx.AsyncClient, query: str, limit: int = 20
) -> List[Dict[str, Any]]:
    """Search arXiv's Atom API. Returns [] on any failure."""
    params = {
        "search_query": f'all:"{query}"',
        "start": 0,
        "max_results": max(1, min(limit, 50)),
        "sortBy": "relevance",
    }
    try:
        response = await client.get(ARXIV_URL, params=params, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            logger.warning("arXiv returned %s for %r", response.status_code, query)
            return []
        root = ET.fromstring(response.content)
    except Exception as exc:
        logger.warning("arXiv search failed for %r: %s", query, exc)
        return []

    results: List[Dict[str, Any]] = []
    for entry in root.findall(f"{ATOM}entry"):
        title = _clean(entry.findtext(f"{ATOM}title"), 300)
        summary = _clean(entry.findtext(f"{ATOM}summary"))
        link = (entry.findtext(f"{ATOM}id") or "").strip()
        if title and link:
            results.append(_paper(title, summary, link, "arxiv"))
    return results


async def search_openalex(
    client: httpx.AsyncClient, query: str, limit: int = 20
) -> List[Dict[str, Any]]:
    """Search OpenAlex. Covers works in their original language, so non-English queries land."""
    params = {
        "search": query,
        "per-page": max(1, min(limit, 50)),
        "mailto": CONTACT_MAILTO,
    }
    try:
        response = await client.get(OPENALEX_URL, params=params, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            logger.warning("OpenAlex returned %s for %r", response.status_code, query)
            return []
        payload = response.json()
    except Exception as exc:
        logger.warning("OpenAlex search failed for %r: %s", query, exc)
        return []

    results: List[Dict[str, Any]] = []
    for item in payload.get("results") or []:
        title = _clean(item.get("display_name"), 300)
        link = item.get("doi") or item.get("id") or ""
        snippet = _clean(_abstract_from_inverted_index(item.get("abstract_inverted_index")))
        if title and link:
            results.append(_paper(title, snippet, link, "openalex"))
    return results


async def search_crossref(
    client: httpx.AsyncClient, query: str, limit: int = 20
) -> List[Dict[str, Any]]:
    """Search Crossref. Also multilingual, and strong on journal metadata."""
    params = {
        "query": query,
        "rows": max(1, min(limit, 50)),
        "select": "title,abstract,DOI,URL",
        "mailto": CONTACT_MAILTO,
    }
    try:
        response = await client.get(CROSSREF_URL, params=params, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            logger.warning("Crossref returned %s for %r", response.status_code, query)
            return []
        payload = response.json()
    except Exception as exc:
        logger.warning("Crossref search failed for %r: %s", query, exc)
        return []

    results: List[Dict[str, Any]] = []
    for item in (payload.get("message") or {}).get("items") or []:
        titles = item.get("title") or []
        title = _clean(titles[0] if titles else "", 300)
        doi = (item.get("DOI") or "").strip()
        link = f"https://doi.org/{doi}" if doi else (item.get("URL") or "")
        snippet = _clean(item.get("abstract"))
        if title and link:
            results.append(_paper(title, snippet, link, "crossref"))
    return results


async def search(query: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Query every academic source in parallel and return their combined results."""
    if not query or not query.strip():
        return []

    async with httpx.AsyncClient(
        follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as client:
        arxiv_results, openalex_results, crossref_results = await asyncio.gather(
            search_arxiv(client, query, limit),
            search_openalex(client, query, limit),
            search_crossref(client, query, limit),
        )

    combined = arxiv_results + openalex_results + crossref_results
    logger.info(
        "Academic search %r: arxiv=%d openalex=%d crossref=%d",
        query,
        len(arxiv_results),
        len(openalex_results),
        len(crossref_results),
    )
    return combined
