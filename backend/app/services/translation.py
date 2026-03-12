"""
Translation service (mocked).

This service provides a clean abstraction for text translation.
The implementation is intentionally mocked so that real translation
providers (OpenAI, DeepL, NLLB, etc.) can be plugged in later.

IMPORTANT RULES:
- Do NOT call any external APIs
- Do NOT hardcode specific providers
- Keep the interface async and simple
"""

from typing import Optional
import logging

logger = logging.getLogger(__name__)

__all__ = ["translate_text"]


async def translate_text(text: Optional[str], target_language: str) -> Optional[str]:
    """Mocked async translation function.

    Args:
        text: The input text to translate. If None or empty, it is returned unchanged.
        target_language: ISO language code or language name describing the target language.

    Returns:
        A mocked translated string in the format "[translated to <target_language>]: <original text>" or
        the original value if text is None or empty.

    IMPORTANT: This function never raises; it always returns a value (or the original input on error).
    """
    try:
        if text is None:
            return None

        original = str(text)
        if original.strip() == "":
            return original

        translated = f"[translated to {target_language}]: {original}"
        return translated

    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Unexpected error in mocked translate_text: %s", exc)
        # On any unexpected error, return the original text (or None) to remain safe for callers
        return text
