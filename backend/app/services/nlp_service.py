"""
NLP Service — Summarization & Keyword Extraction

  - summarize_paper(): 2-sentence AI summary via Gemini
  - extract_keywords(): TF-IDF top-k keywords (fully local, no API)
"""

import logging
import re
from typing import List, Optional, Dict, Any

from app.core.config import settings

logger = logging.getLogger(__name__)


class NLPService:
    def __init__(self):
        self._llm = None

    def _get_llm(self):
        if self._llm is None and settings.GOOGLE_API_KEY:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self._llm = ChatGoogleGenerativeAI(
                    google_api_key=settings.GOOGLE_API_KEY,
                    model="gemini-2.0-flash",
                    temperature=0.2,
                    convert_system_message_to_human=True,
                )
            except Exception as e:
                logger.error(f"Failed to init LLM for NLP: {e}")
        return self._llm

    async def summarize_paper(self, title: str, abstract: str) -> Optional[str]:
        """
        Generate a 2-sentence plain-language summary of a research paper.
        Returns None if LLM is unavailable or on error.
        """
        llm = self._get_llm()
        if not llm:
            return None

        text = f"Title: {title}\nAbstract: {abstract}"
        if not text.strip() or len(text) < 50:
            return None

        prompt = f"""Summarize this research paper in exactly 2 concise sentences for a general academic audience.
Focus on: what was studied, what was found. Be specific, avoid vague language.

{text}

Summary:"""
        try:
            response = await llm.ainvoke(prompt)
            summary = response.content.strip()
            # Truncate to 2 sentences max
            sentences = re.split(r'(?<=[.!?])\s+', summary)
            return " ".join(sentences[:2])
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return None

    def extract_keywords(self, text: str, top_k: int = 5) -> List[str]:
        """
        Extract top-k keywords from text using TF-IDF.
        Fully local — no API calls needed.
        """
        if not text or len(text.strip()) < 20:
            return []

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer(
                max_features=200,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
            )
            tfidf_matrix = vectorizer.fit_transform([text])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]
            top_indices = scores.argsort()[-top_k:][::-1]
            keywords = [
                feature_names[i].title()
                for i in top_indices
                if scores[i] > 0
            ]
            return keywords

        except Exception as e:
            logger.error(f"Keyword extraction failed: {e}")
            return []

    async def enrich_paper(self, paper: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add 'keywords' and optionally 'summary' to a paper dict.
        keywords are always computed (local TF-IDF).
        summary is AI-powered when available.
        """
        title = paper.get("title", "")
        snippet = paper.get("snippet", "") or paper.get("abstract", "") or ""
        combined_text = f"{title} {snippet}"

        # Always extract keywords (local, fast)
        paper["keywords"] = self.extract_keywords(combined_text, top_k=5)

        # Summary only if abstract/snippet is substantial
        if len(snippet) > 80:
            paper["summary"] = await self.summarize_paper(title, snippet)
        else:
            paper["summary"] = None

        return paper

    async def batch_enrich(
        self,
        papers: List[Dict[str, Any]],
        summarize: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Enrich a list of papers with keywords (and optionally summaries).
        summarize=False by default to avoid LLM call overhead per result.
        """
        import asyncio

        if summarize:
            tasks = [self.enrich_paper(p) for p in papers]
            return list(await asyncio.gather(*tasks))
        else:
            # Just extract keywords locally (no async needed)
            for paper in papers:
                title = paper.get("title", "")
                snippet = paper.get("snippet", "") or paper.get("abstract", "") or ""
                combined_text = f"{title} {snippet}"
                paper["keywords"] = self.extract_keywords(combined_text, top_k=5)
                paper["summary"] = None
            return papers


# Singleton
nlp_service = NLPService()
