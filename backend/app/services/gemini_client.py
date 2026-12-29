"""
Gemini REST client — text generation and embeddings over plain HTTP.

Deliberately SDK-free: the backend used to pull sentence-transformers + torch
for local embeddings and LangChain for the LLM calls. Both are heavy (torch
alone is several hundred MB resident), which does not fit a 512 MB instance.
Everything here talks to the public Gemini REST API with httpx instead.

Every call is bounded. A search must never spend minutes inside a retry loop:
the embedding path has one wall-clock budget for the whole call, a short
per-request timeout, a small number of attempts, and a cooldown after a quota
error, so a throttled key degrades the ranking to its local fallback in about a
second instead of holding the request for minutes.
"""

import logging
import os
import time
from typing import List, Optional, Sequence, Tuple

import httpx
import numpy as np

logger = logging.getLogger(__name__)

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"

# Current served models (see ai.google.dev/gemini-api/docs/models).
# The first entry is the default; the next is tried when it is overloaded,
# which the Gemini API reports as a 503 rather than a 4xx.
# Ordered fastest-first: the translation and query-expansion prompts are short,
# and a lite model answers them in a second or two where the full flash models
# were timing out from the deploy host.
TEXT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_TEXT_MODELS = ("gemini-3.1-flash-lite", "gemini-3.8-flash")
TEXT_TIMEOUT = 12.0       # per request, per model
MAX_TEXT_MODELS = 2       # one primary + one fallback: 2 x TEXT_TIMEOUT worst case

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768          # Matryoshka output size; smaller payload than the 3072 default
EMBED_BATCH = 50         # texts per request: half of Gemini's 100 limit
EMBED_MAX_CHARS = 1500   # title + abstract snippet; bounds the tokens per request
EMBED_TIMEOUT = 10.0     # per request
EMBED_BUDGET_SECONDS = 12.0  # whole embed_texts_sync call, every batch included
EMBED_ATTEMPTS = 2       # per batch, only for genuinely transient 5xx
EMBED_BACKOFF_SECONDS = 1.5
# A 429 is not retried at all. It either means "slow down" or "the free-tier
# quota for this model is gone for the day", and neither clears in the seconds a
# web request can afford. The whole process stops asking until the cooldown ends,
# and ranking falls back to its local vectors in the meantime.
EMBED_QUOTA_COOLDOWN = 300.0
EMBED_RATE_COOLDOWN = 60.0
EMBED_RETRYABLE = frozenset({500, 502, 503, 504})

_embed_blocked_until = 0.0


def embeddings_blocked_for() -> float:
    """Seconds left on the embedding cooldown; 0.0 when embeddings may be tried."""
    return max(0.0, _embed_blocked_until - time.monotonic())


def _block_embeddings(seconds: float, reason: str) -> None:
    global _embed_blocked_until
    until = time.monotonic() + seconds
    if until > _embed_blocked_until:
        _embed_blocked_until = until
        logger.warning("Gemini embeddings paused for %.0fs (%s)", seconds, reason)


def reset_embedding_cooldown() -> None:
    """Clear the cooldown (used by tests, and after a key or quota change)."""
    global _embed_blocked_until
    _embed_blocked_until = 0.0


def api_key() -> str:
    """Read the key from settings (env-driven) each call, so a late env change is picked up."""
    try:
        from app.core.config import settings
        if settings.GOOGLE_API_KEY:
            return settings.GOOGLE_API_KEY
    except Exception:  # pragma: no cover - settings import should always work
        pass
    return os.getenv("GOOGLE_API_KEY", "")


def _extract_text(payload: dict) -> Optional[str]:
    for candidate in payload.get("candidates") or []:
        parts = ((candidate.get("content") or {}).get("parts")) or []
        text = "".join(part.get("text", "") for part in parts).strip()
        if text:
            return text
    return None


def _text_body(prompt: str, temperature: float) -> dict:
    return {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }


def _is_quota_error(response: httpx.Response) -> bool:
    """True when the 429/403 is the model quota, not a short-term rate limit."""
    body = (response.text or "").lower()
    return "quota" in body or "resource_exhausted" in body


async def generate_text(
    prompt: str,
    temperature: float = 0.3,
    model: str = TEXT_MODEL,
    timeout: float = TEXT_TIMEOUT,
) -> Optional[str]:
    """
    Single-turn generation with a bounded retry.

    Gemini returns 503 when a model is at capacity and can also stall; either way
    one attempt per model, then the next model in the chain, keeps a request from
    hanging for a minute and falling back to English-only results. A quota error
    stops the chain instead of spending the second model's timeout on the same
    answer.
    """
    key = api_key()
    if not key:
        logger.warning("Gemini call skipped: GOOGLE_API_KEY not set")
        return None

    models = [model] + [m for m in FALLBACK_TEXT_MODELS if m != model]
    models = models[:MAX_TEXT_MODELS]
    for attempt, name in enumerate(models):
        url = f"{API_ROOT}/models/{name}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    url, json=_text_body(prompt, temperature), headers={"x-goog-api-key": key}
                )
        except Exception as exc:
            logger.warning(
                "Gemini %s request error (%s): %s", name, type(exc).__name__, exc
            )
            continue

        if response.status_code == 200:
            text = _extract_text(response.json())
            if text:
                if attempt:
                    logger.info("Gemini answered with fallback model %s", name)
                return text
            logger.warning("Gemini %s returned no text", name)
            continue

        logger.warning(
            "Gemini %s failed (%s): %s", name, response.status_code, response.text[:200]
        )
        if response.status_code in (400, 401, 403, 404):
            # A bad key or a retired model will fail the same way on every model.
            break
        if response.status_code == 429 and _is_quota_error(response):
            break

    return None


def generate_text_sync(
    prompt: str,
    temperature: float = 0.3,
    model: str = TEXT_MODEL,
    timeout: float = 10.0,
) -> Optional[str]:
    """Blocking variant with the same bounded retry, for the synchronous clustering path."""
    key = api_key()
    if not key:
        return None

    models = ([model] + [m for m in FALLBACK_TEXT_MODELS if m != model])[:MAX_TEXT_MODELS]
    for name in models:
        url = f"{API_ROOT}/models/{name}:generateContent"
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    url, json=_text_body(prompt, temperature), headers={"x-goog-api-key": key}
                )
        except Exception as exc:
            logger.warning(
                "Gemini %s request error (%s): %s", name, type(exc).__name__, exc
            )
            continue

        if response.status_code == 200:
            text = _extract_text(response.json())
            if text:
                return text
            continue

        logger.warning(
            "Gemini %s failed (%s): %s", name, response.status_code, response.text[:200]
        )
        if response.status_code in (400, 401, 403, 404):
            break
        if response.status_code == 429 and _is_quota_error(response):
            break

    return None


def _embed_request(text: str, dim: Optional[int]) -> dict:
    request = {
        "model": f"models/{EMBED_MODEL}",
        "content": {"parts": [{"text": text}]},
        "taskType": "SEMANTIC_SIMILARITY",
    }
    if dim:
        request["outputDimensionality"] = dim
    return request


def embed_texts_sync(
    texts: Sequence[str],
    dim: Optional[int] = EMBED_DIM,
    timeout: float = EMBED_TIMEOUT,
    budget: float = EMBED_BUDGET_SECONDS,
) -> Optional[np.ndarray]:
    """
    Embed a list of strings with the Gemini embedding endpoint.

    Returns an (n, d) float32 array, or None when embeddings are unavailable
    (no key, cooldown, HTTP error, budget exhausted, malformed response) so
    callers can fall back to local vectors.

    The whole call is capped at `budget` seconds and every batch is either
    embedded or the call gives up: no per-batch halving, no retry of a 429, and
    no partial result set. A failed embed has to be cheap, because the caller has
    a working fallback and the alternative is a request that never returns.
    """
    cleaned = [(text or "unknown").strip()[:EMBED_MAX_CHARS] or "unknown" for text in texts]
    if not cleaned:
        return None

    key = api_key()
    if not key:
        logger.warning("Embedding call skipped: GOOGLE_API_KEY not set")
        return None

    cooling = embeddings_blocked_for()
    if cooling > 0:
        logger.info("Embeddings skipped: quota cooldown has %.0fs left", cooling)
        return None

    deadline = time.monotonic() + budget
    vectors: List[List[float]] = []

    try:
        with httpx.Client(timeout=timeout) as client:
            current_dim = dim
            for start in range(0, len(cleaned), EMBED_BATCH):
                if time.monotonic() >= deadline:
                    logger.warning(
                        "Embeddings budget of %.0fs spent after %d of %d texts",
                        budget,
                        start,
                        len(cleaned),
                    )
                    return None
                chunk = cleaned[start:start + EMBED_BATCH]
                values, current_dim = _embed_batch(client, chunk, current_dim, key, deadline, timeout)
                if values is None:
                    logger.warning(
                        "Embeddings unavailable — %d of %d texts not embedded, using local fallback",
                        len(cleaned) - start,
                        len(cleaned),
                    )
                    return None
                vectors.extend(values)

        return np.asarray(vectors, dtype=np.float32)
    except Exception as exc:
        logger.error("Gemini embeddings request error: %s", exc)
        return None


def _embed_batch(
    client: httpx.Client,
    chunk: Sequence[str],
    dim: Optional[int],
    key: str,
    deadline: float,
    timeout: float,
) -> Tuple[Optional[List[List[float]]], Optional[int]]:
    """One batchEmbedContents call. Returns (vectors, dim); vectors is None on any failure."""
    url = f"{API_ROOT}/models/{EMBED_MODEL}:batchEmbedContents"

    for attempt in range(EMBED_ATTEMPTS):
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            logger.warning("Embedding batch skipped: %.1fs left in the budget", remaining)
            return None, dim

        body = {"requests": [_embed_request(text, dim) for text in chunk]}
        try:
            response = client.post(
                url,
                json=body,
                headers={"x-goog-api-key": key},
                timeout=min(timeout, remaining),
            )
        except Exception as exc:
            logger.warning(
                "Gemini embeddings request error (attempt %d/%d, %d texts): %s",
                attempt + 1,
                EMBED_ATTEMPTS,
                len(chunk),
                exc,
            )
            if attempt + 1 < EMBED_ATTEMPTS:
                time.sleep(min(EMBED_BACKOFF_SECONDS, max(0.0, deadline - time.monotonic())))
            continue

        if response.status_code == 200:
            payload = response.json()
            embeddings = payload.get("embeddings") or []
            if len(embeddings) != len(chunk):
                logger.error(
                    "Gemini embeddings returned %d vectors for %d inputs",
                    len(embeddings),
                    len(chunk),
                )
                return None, dim
            return [item.get("values") or [] for item in embeddings], dim

        if response.status_code == 400 and dim:
            # Some model revisions reject outputDimensionality; drop to native size.
            logger.warning("Embedding rejected dim=%s, retrying at native size", dim)
            dim = None
            continue

        if response.status_code in (429, 403):
            # Never retried: either a rate limit or the model quota is gone.
            quota = _is_quota_error(response)
            _block_embeddings(
                EMBED_QUOTA_COOLDOWN if quota else EMBED_RATE_COOLDOWN,
                f"HTTP {response.status_code} on embeddings",
            )
            logger.warning(
                "Gemini embeddings throttled (%s, %d texts): %s",
                response.status_code,
                len(chunk),
                response.text[:200],
            )
            return None, dim

        if response.status_code in EMBED_RETRYABLE and attempt + 1 < EMBED_ATTEMPTS:
            logger.warning(
                "Gemini embeddings transient failure (%s, attempt %d/%d, %d texts): %s",
                response.status_code,
                attempt + 1,
                EMBED_ATTEMPTS,
                len(chunk),
                response.text[:200],
            )
            time.sleep(min(EMBED_BACKOFF_SECONDS, max(0.0, deadline - time.monotonic())))
            continue

        logger.error(
            "Gemini embeddings failed (%s): %s", response.status_code, response.text[:300]
        )
        return None, dim

    return None, dim
