from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import logging
from app.services.semantic_scholar import search_papers
from app.services.translation import translate_text

logger = logging.getLogger(__name__)

router = APIRouter()

class SearchRequest(BaseModel):
    query: str
    preferred_language: str = "en"
    limit: int = 10
    offset: int = 0

class PaperItem(BaseModel):
    paper_id: str
    title: str
    abstract: Optional[str]
    original_language: Optional[str]
    source: str
    url: Optional[str]

class MetaInfo(BaseModel):
    source: str
    rate_limited: bool = False

class SearchResponse(BaseModel):
    query: str
    preferred_language: str
    papers: List[PaperItem]
    meta: Optional[MetaInfo] = None

@router.post("/", response_model=SearchResponse)
async def search_papers_endpoint(request: SearchRequest):
    """Search endpoint for research discovery. Calls Semantic Scholar service and normalizes results."""
    try:
        logger.info("Calling global search for query=%s", request.query)
        from app.services.research_agent import research_agent
        
        # Use our new global search agent which handles multilingual queries, parallel searching, and translation
        global_results = await research_agent.global_search(
            query=request.query, 
            user_language=request.preferred_language,
            offset=request.offset,
            limit=request.limit
        )
        
        papers = []
        for item in global_results:
             papers.append(PaperItem(
                paper_id=item.get("link") or item.get("id", "unknown"),
                title=item.get("title"),
                abstract=item.get("snippet"),
                original_language=item.get("source_language", "unknown"),
                source=f"web_search_{item.get('source_language', 'en')}",
                url=item.get("link")
             ))

        meta = MetaInfo(source="global_research_agent", rate_limited=False)

        return SearchResponse(query=request.query, preferred_language=request.preferred_language, papers=papers, meta=meta)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


