import logging
from typing import Tuple

logger = logging.getLogger(__name__)

async def detect_language(text: str) -> Tuple[str, float]:
    """
    Detect the language of a given text
    Returns: (language_code, confidence)
    """
    try:
        from langdetect import detect, detect_langs
        
        lang_code = detect(text)
        lang_prob = detect_langs(text)[0].prob
        
        return lang_code, lang_prob
    
    except Exception as e:
        logger.error(f"Error detecting language: {str(e)}")
        raise
