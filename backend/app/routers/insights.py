from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from collections import Counter
import logging

from app.services.research_agent import research_agent

logger = logging.getLogger(__name__)

router = APIRouter()

class InsightRequest(BaseModel):
    query: str

class SuggestRequest(BaseModel):
    query: str

@router.post("/insights")
async def get_insights(request: InsightRequest):
    """
    Generate structured insights based on global search results.
    """
    try:
        # Fetch results without translating everything to save time for insights
        results = await research_agent.global_search(
            query=request.query, 
            user_language="en", # use generic for analysis
            limit=50,
            use_ranking=False
        )
        
        if not results:
            return {"error": "No results found to generate insights."}

        languages = [r.get("source_language", "unknown") for r in results]
        lang_counts = Counter(languages)
        
        # Identify underrepresented languages (arbitrary threshold < 5% of results)
        total = sum(lang_counts.values())
        underrepresented = [lang for lang, count in lang_counts.items() if count / total < 0.05]
        
        # Extract topics via clustering service
        from app.services.clustering_service import topic_clusterer
        clustered = topic_clusterer.cluster(results)
        
        topic_counts = Counter([r.get("cluster_label", "Unknown") for r in clustered])
        dominant_topics = [topic for topic, count in topic_counts.most_common(3)]

        # Generate a summary using LLM if available
        summary = "Diverse insights available."
        if research_agent.llm:
            try:
                top_titles = [r.get('title', '') for r in results[:10]]
                prompt = f"""Based on the following academic paper titles related to '{request.query}', provide a 2 sentence analytical summary of the research landscape:
                {top_titles}"""
                response = await research_agent.llm.ainvoke(prompt)
                summary = response.content.strip()
            except Exception as e:
                logger.error(f"Insight summary generation failed: {e}")

        return {
            "top_languages": [lang for lang, count in lang_counts.most_common(3)],
            "underrepresented_languages": underrepresented,
            "dominant_topics": dominant_topics,
            "insight_summary": summary
        }

    except Exception as e:
        logger.error(f"Insights API error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/suggest")
async def suggest_queries(request: SuggestRequest):
    """
    Generate query suggestions based on the user's current query.
    """
    if not research_agent.llm:
         return {"suggestions": [f"{request.query} research", f"{request.query} review", f"{request.query} methodology"]}
         
    try:
        prompt = f"""Given the academic research query: "{request.query}", suggest 3 highly specific, advanced related research queries. 
        Return ONLY a comma-separated list of the 3 suggestions."""
        response = await research_agent.llm.ainvoke(prompt)
        suggestions = [s.strip() for s in response.content.split(',') if s.strip()]
        return {"suggestions": suggestions[:3]}
    except Exception as e:
        logger.error(f"Suggest API error: {e}")
        return {"suggestions": [f"{request.query} recent papers"]}
