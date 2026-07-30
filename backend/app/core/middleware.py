"""
Middleware — Latency Logging + Rate Limit Tracking
"""
import time
import logging
from collections import defaultdict
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

# In-memory rate limit tracking (per IP, per minute)
_request_counts: dict = defaultdict(list)


class LatencyLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response: Response = await call_next(request)
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        logger.info(
            f"{request.method} {request.url.path} "
            f"→ {response.status_code} [{latency_ms}ms]"
        )
        response.headers["X-Response-Time-Ms"] = str(latency_ms)
        return response
