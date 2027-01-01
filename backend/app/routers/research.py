import ipaddress
import logging
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import Optional

from app.routers.search import MAX_QUERY_CHARS
from app.services.research_agent import research_agent

logger = logging.getLogger(__name__)

router = APIRouter()

# A language name, not a sentence: the value goes into the translation prompt.
MAX_TARGET_LANGUAGE_CHARS = 50

# The longest article address worth fetching. Anything past this is not a link
# to a paper, and the server fetches whatever arrives here.
MAX_URL_CHARS = 2048


def _fetchable_url(value: str) -> str:
    """Reject an address the server should not fetch on a caller's behalf.

    /translate-url fetches the URL it is given, so without this a caller can
    point the server at its own admin port, at another service on the same
    network, or at a cloud metadata address. A hostname that resolves to a
    private address still gets through: closing that means checking the
    resolved IP at fetch time, which is a change to the fetch, not to the model.
    """
    value = value.strip()
    if len(value) > MAX_URL_CHARS:
        raise ValueError(f"url must be at most {MAX_URL_CHARS} characters")
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https"):
        raise ValueError("url must be an http or https address")
    raw_host = parts.hostname
    if not raw_host:
        raise ValueError("url must include a host")
    # A trailing dot is the same name to DNS ("localhost." is localhost), and
    # lower case is the same name too, so normalise before comparing.
    host = raw_host.rstrip(".").lower()
    if not host:
        raise ValueError("url must include a host")
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError("url must not point at this machine")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return value  # a name, not an address
    if (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_unspecified
    ):
        raise ValueError("url must not point at a private address")
    return value


class ResearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    target_language: str = Field(
        default="Spanish", min_length=1, max_length=MAX_TARGET_LANGUAGE_CHARS
    )

class ResearchResponse(BaseModel):
    query: str
    title: Optional[str] = None
    url: Optional[str] = None
    snippet: Optional[str] = None
    original_content_preview: Optional[str] = None
    translated_content: Optional[str] = None
    error: Optional[str] = None

@router.post("/process", response_model=ResearchResponse)
async def process_research(request: ResearchRequest):
    """
    Search for a research article, extract its content, and translate it.
    """
    try:
        result = await research_agent.process_request(request.query, request.target_language)
        
        if "error" in result:
             return ResearchResponse(query=request.query, error=result["error"])
             
        return ResearchResponse(
            query=request.query,
            title=result.get("title"),
            url=result.get("url"),
            snippet=result.get("snippet"),
            original_content_preview=result.get("original_content_preview"),
            translated_content=result.get("translated_content")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class TranslationRequest(BaseModel):
    url: str = Field(min_length=1, max_length=MAX_URL_CHARS)
    target_language: str = Field(
        default="Spanish", min_length=1, max_length=MAX_TARGET_LANGUAGE_CHARS
    )

    @field_validator("url")
    @classmethod
    def _url_is_safe_to_fetch(cls, value: str) -> str:
        return _fetchable_url(value)

class TranslationResponse(BaseModel):
    url: str
    original_content_preview: Optional[str] = None
    translated_content: Optional[str] = None
    error: Optional[str] = None

@router.post("/translate-url", response_model=TranslationResponse)
async def translate_url_endpoint(request: TranslationRequest):
    """
    Extract content from a specific URL and translate it.
    """
    try:
        result = await research_agent.translate_article(request.url, request.target_language)
        return TranslationResponse(
            url=request.url,
            original_content_preview=result.get("original_content_preview"),
            translated_content=result.get("translated_content")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
