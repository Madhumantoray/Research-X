from fastapi import APIRouter
from pydantic import BaseModel, Field
from collections import Counter
import asyncio
import logging

from app.core.config import settings
from app.routers.search import MAX_QUERY_CHARS
from app.services.research_agent import research_agent
from app.services.gemini_client import generate_text

logger = logging.getLogger(__name__)

router = APIRouter()

# The summary is one short paragraph of decoration over data the caller already
# has, so it gets a hard ceiling: no summary is a fine answer, a minute of
# waiting is not.
SUMMARY_TIMEOUT_SECONDS = 10.0


class InsightRequest(BaseModel):
    # The same ceiling the search endpoint applies. This route puts the query
    # into an academic search and into an LLM prompt, so an unbounded one costs
    # the same bill and the same long request as an unbounded search.
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)

class SuggestRequest(BaseModel):
    # Also a prompt input, and an empty query asks the model to suggest related
    # queries for nothing.
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


def _fallback_summary(query: str, results: list, top_languages: list, dominant_topics: list) -> str:
    """Plain, true sentence built from the numbers, for when the model is unavailable."""
    parts = [f"{len(results)} papers"]
    if top_languages:
        parts.append(f"mostly in {', '.join(top_languages[:2])}")
    if dominant_topics:
        parts.append(f"led by {', '.join(dominant_topics[:2])}")
    return f"Results for '{query}': " + ", ".join(parts) + "."


@router.post("/insights")
async def get_insights(request: InsightRequest):
    """
    Structured insights over a query's result set.

    Deliberately cheap: one pass of the academic sources, no ranking and no
    translation, because the caller (the results page) already paid for the real
    search. This endpoint used to run the whole multilingual pipeline a second
    time per page load, then fail on an attribute that no longer exists.
    """
    results = []
    try:
        results = await research_agent.global_search(
            query=request.query,
            user_language="en",
            limit=30,
            use_ranking=False,
            translate=False,
        )
    except Exception as e:
        logger.error("Insights search failed: %s", e, exc_info=True)

    if not results:
        return {
            "top_languages": [],
            "underrepresented_languages": [],
            "dominant_topics": [],
            "insight_summary": f"No results to analyse for '{request.query}' yet.",
        }

    languages = [r.get("source_language", "unknown") for r in results]
    lang_counts = Counter(languages)
    total = sum(lang_counts.values()) or 1

    # Underrepresented languages (< 5% of results)
    underrepresented = [lang for lang, count in lang_counts.items() if count / total < 0.05]

    topic_counts = Counter([r.get("cluster_label", "Unknown") for r in results])
    dominant_topics = [topic for topic, _ in topic_counts.most_common(3)]

    summary = _fallback_summary(
        request.query, results, [l for l, _ in lang_counts.most_common(3)], dominant_topics
    )
    if settings.GOOGLE_API_KEY:
        try:
            top_titles = [r.get("title", "") for r in results[:10]]
            prompt = f"""Based on the following academic paper titles related to '{request.query}', provide a 2 sentence analytical summary of the research landscape:
            {top_titles}"""
            generated = await asyncio.wait_for(
                generate_text(prompt, temperature=0.3, timeout=SUMMARY_TIMEOUT_SECONDS - 2),
                timeout=SUMMARY_TIMEOUT_SECONDS,
            )
            if generated and generated.strip():
                summary = generated.strip()
        except asyncio.TimeoutError:
            logger.warning("Insight summary timed out — using the computed summary")
        except Exception as e:
            logger.error("Insight summary generation failed: %s", e)

    return {
        "top_languages": [lang for lang, _ in lang_counts.most_common(3)],
        "underrepresented_languages": underrepresented,
        "dominant_topics": dominant_topics,
        "insight_summary": summary,
    }


@router.post("/suggest")
async def suggest_queries(request: SuggestRequest):
    """
    Generate query suggestions based on the user's current query.
    """
    fallback = {
        "suggestions": [
            f"{request.query} research",
            f"{request.query} review",
            f"{request.query} methodology",
        ]
    }
    if not settings.GOOGLE_API_KEY:
        return fallback

    try:
        prompt = f"""Given the academic research query: "{request.query}", suggest 3 highly specific, advanced related research queries. 
        Return ONLY a comma-separated list of the 3 suggestions."""
        content = await asyncio.wait_for(
            generate_text(prompt, temperature=0.3, timeout=8.0), timeout=10.0
        )
        if not content:
            return fallback
        suggestions = [s.strip() for s in content.split(",") if s.strip()]
        return {"suggestions": suggestions[:3] or fallback["suggestions"]}
    except Exception as e:
        logger.error(f"Suggest API error: {e}")
        return fallback
