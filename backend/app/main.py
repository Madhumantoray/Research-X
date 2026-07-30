from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from app.core.config import settings
from app.core.logging import setup_logging
from app.core.middleware import LatencyLoggingMiddleware
from app.routers import health, search, research, insights
import logging

setup_logging()
logger = logging.getLogger(__name__)

# ── Rate Limiter ──────────────────────────────────────────────────────────────
# Limits each unique IP to 60 search requests per minute.
# If the limit is exceeded, slowapi returns HTTP 429 with a clear error.
# This answers the question: "What happens if 100 users hit the API at once?"
limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])

app = FastAPI(
    title="Research-X API",
    description="Backend API for Research Paper Discovery with ML Ranking",
    version="2.0.0"
)

# Attach rate limiter state and handler
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── Middleware ────────────────────────────────────────────────────────────────
app.add_middleware(LatencyLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(health.router, tags=["health"])
app.include_router(search.router, prefix="/api/search", tags=["search"])
app.include_router(research.router, prefix="/api/research", tags=["research"])
app.include_router(insights.router, prefix="/api/data", tags=["insights"])


@app.get("/api/metrics", tags=["monitoring"])
async def get_metrics():
    """
    Service health + ML status endpoint.
    Returns version, ranking status, and embedding model info.
    """
    from app.services.embedding_service import embedding_service
    model_loaded = embedding_service._model is not None
    logger.info("Metrics endpoint called | model_loaded=%s", model_loaded)
    return {
        "status": "ok",
        "version": "2.0.0",
        "ml_ranking": "enabled",
        "debug_ranking": settings.DEBUG_RANKING,
        "embedding_model": embedding_service._model_name,
        "embedding_model_loaded": model_loaded,
        "rate_limit": "60/minute per IP",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
