"""
Gemini REST client — text generation and embeddings over plain HTTP.

Deliberately SDK-free: the backend used to pull sentence-transformers + torch
for local embeddings and LangChain for the LLM calls. Both are heavy (torch
alone is several hundred MB resident), which does not fit a 512 MB instance.
Everything here talks to the public Gemini REST API with httpx instead.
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
# The first entry is the default; the rest are tried when it is overloaded,
# which the Gemini API reports as a 503 rather than a 4xx.
# Ordered fastest-first: the translation and query-expansion prompts are short,
# and a lite model answers them in a second or two where the full flash models
# were timing out from the deploy host.
TEXT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_TEXT_MODELS = ("gemini-3.1-flash-lite", "gemini-3.8-flash")
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768          # Matryoshka output size; smaller payload than the 3072 default
EMBED_BATCH = 50         # texts per request: half of Gemini's 100 limit, so one
                         # slow or throttled batch cannot sink a whole result set
EMBED_MAX_CHARS = 1500   # title + abstract snippet; bounds the tokens per request
EMBED_ATTEMPTS = 3
EMBED_BACKOFF_SECONDS = (2.0, 6.0)
# 429 (quota / rate) and the 5xx family are transient: the same batch usually
# goes through a few seconds later, so they are retried rather than dropped.
EMBED_RETRYABLE = frozenset({429, 500, 502, 503, 504})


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


async def generate_text(
    prompt: str,
    temperature: float = 0.3,
    model: str = TEXT_MODEL,
    timeout: float = 25.0,
) -> Optional[str]:
    """
    Single-turn generation with a bounded retry.

    Gemini returns 503 when a model is at capacity and can also stall; either way
    one attempt per model, then the next model in the chain, keeps a request from
    hanging for a minute and falling back to English-only results.
    """
    key = api_key()
    if not key:
        logger.warning("Gemini call skipped: GOOGLE_API_KEY not set")
        return None

    models = [model] + [m for m in FALLBACK_TEXT_MODELS if m != model]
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

    return None


def generate_text_sync(
    prompt: str,
    temperature: float = 0.3,
    model: str = TEXT_MODEL,
    timeout: float = 15.0,
) -> Optional[str]:
    """Blocking variant with the same bounded retry, for the synchronous clustering path."""
    key = api_key()
    if not key:
        return None

    models = [model] + [m for m in FALLBACK_TEXT_MODELS if m != model]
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
    timeout: float = 45.0,
) -> Optional[np.ndarray]:
    """
    Embed a list of strings with the Gemini embedding endpoint.

    Returns an (n, d) float32 array, or None when embeddings are unavailable
    (no key, HTTP error, malformed response) so callers can degrade gracefully.

    Every batch is retried on transient errors and split in half if it still
    fails, so one oversized or throttled request costs a smaller batch rather
    than the whole ranking. A search embeds a few hundred candidates at once;
    losing all of them silently is what made every result look unranked.
    """
    cleaned = [(text or "unknown").strip()[:EMBED_MAX_CHARS] or "unknown" for text in texts]
    if not cleaned:
        return None

    key = api_key()
    if not key:
        logger.warning("Embedding call skipped: GOOGLE_API_KEY not set")
        return None

    vectors: List[List[float]] = []

    try:
        with httpx.Client(timeout=timeout) as client:
            current_dim = dim
            for start in range(0, len(cleaned), EMBED_BATCH):
                chunk = cleaned[start:start + EMBED_BATCH]
                values, current_dim = _embed_chunk(client, chunk, current_dim, key)
                if values is None:
                    logger.error(
                        "Gemini embeddings unavailable — %d of %d texts could not be embedded",
                        len(cleaned) - start,
                        len(cleaned),
                    )
                    return None
                vectors.extend(values)

        return np.asarray(vectors, dtype=np.float32)
    except Exception as exc:
        logger.error("Gemini embeddings request error: %s", exc)
        return None


def _embed_chunk(
    client: httpx.Client,
    chunk: Sequence[str],
    dim: Optional[int],
    key: str,
) -> Tuple[Optional[List[List[float]]], Optional[int]]:
    """Embed one batch, halving it when it keeps failing. Returns (vectors, dim)."""
    values, dim = _embed_batch(client, chunk, dim, key)
    if values is not None:
        return values, dim

    if len(chunk) == 1:
        logger.error("Gemini embeddings failed for a single text; giving up on this batch")
        return None, dim

    middle = len(chunk) // 2
    logger.warning("Gemini embeddings failed for %d texts; retrying as two smaller batches", len(chunk))
    left, dim = _embed_chunk(client, chunk[:middle], dim, key)
    right, dim = _embed_chunk(client, chunk[middle:], dim, key)
    if left is None or right is None:
        return None, dim
    return left + right, dim


def _embed_batch(
    client: httpx.Client,
    chunk: Sequence[str],
    dim: Optional[int],
    key: str,
) -> Tuple[Optional[List[List[float]]], Optional[int]]:
    """One batchEmbedContents call with bounded retries on transient errors."""
    url = f"{API_ROOT}/models/{EMBED_MODEL}:batchEmbedContents"

    for attempt in range(EMBED_ATTEMPTS):
        body = {"requests": [_embed_request(text, dim) for text in chunk]}
        try:
            response = client.post(url, json=body, headers={"x-goog-api-key": key})
        except Exception as exc:
            logger.warning(
                "Gemini embeddings request error (attempt %d/%d, %d texts): %s",
                attempt + 1,
                EMBED_ATTEMPTS,
                len(chunk),
                exc,
            )
            if attempt + 1 < EMBED_ATTEMPTS:
                time.sleep(EMBED_BACKOFF_SECONDS[min(attempt, len(EMBED_BACKOFF_SECONDS) - 1)])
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

        if response.status_code in EMBED_RETRYABLE:
            logger.warning(
                "Gemini embeddings throttled (%s, attempt %d/%d, %d texts): %s",
                response.status_code,
                attempt + 1,
                EMBED_ATTEMPTS,
                len(chunk),
                response.text[:200],
            )
            if attempt + 1 < EMBED_ATTEMPTS:
                time.sleep(EMBED_BACKOFF_SECONDS[min(attempt, len(EMBED_BACKOFF_SECONDS) - 1)])
            continue

        logger.error(
            "Gemini embeddings failed (%s): %s", response.status_code, response.text[:300]
        )
        return None, dim

    return None, dim
