from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any

from app.services.research_agent import research_agent

router = APIRouter()

class ResearchRequest(BaseModel):
    query: str
    target_language: str = "Spanish"  # Default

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
    url: str
    target_language: str = "Spanish"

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
