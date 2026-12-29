import logging
import itertools
import asyncio
import json
import hashlib
from typing import Optional, Dict, Any, List

from bs4 import BeautifulSoup
import httpx

from app.core.config import settings
from app.services import academic_search
from app.services.gemini_client import generate_text

logger = logging.getLogger(__name__)

# Results requested per language per source. Ten languages x three sources at
# this size keeps one search to a few seconds of network time and bounds how
# many candidates the ranker and the clusterer have to vectorise.
PER_LANGUAGE_RESULTS = 10

# Hard ceiling on the candidates that go through ranking. MMR is O(n^2) and the
# whole set is embedded, so an unbounded set is unbounded latency; the first 120
# interleaved candidates already carry every language.
MAX_RANK_CANDIDATES = 120

# Wall-clock ceilings per stage. Every one of these used to be unbounded, which
# is how a single search could hold a worker for minutes.
QUERY_BUDGET_SECONDS = 15.0
SEARCH_BUDGET_SECONDS = 25.0
TRANSLATE_BUDGET_SECONDS = 20.0


class ResearchAgent:
    def __init__(self):
        # LLM calls go through app.services.gemini_client (plain REST, no SDK).
        if settings.GOOGLE_API_KEY:
            logger.info("ResearchAgent initialized with Google API Key")
        else:
            logger.error(
                "GOOGLE_API_KEY NOT FOUND in settings! Multilingual features will be disabled."
            )

    async def search_articles(self, query: str) -> str:
        """Search academic sources and return the results as a plain-text block."""
        results = await self.search_only(query, limit=10)
        if not results:
            return "No results found due to error."
        return "\n\n".join(
            f"{item.get('title', '')}\n{item.get('snippet', '')}\n{item.get('link', '')}"
            for item in results
        )

    async def extract_content(self, url: str) -> str:
        """Extract main text content from a given URL using BeautifulSoup."""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            async with httpx.AsyncClient() as client:
                resp = await client.get(url, headers=headers, timeout=10.0)
            if resp.status_code != 200:
                return f"Failed to fetch content. Status code: {resp.status_code}"

            soup = BeautifulSoup(resp.content, 'html.parser')

            article = soup.find('article')
            if article:
                text = article.get_text(separator='\n\n', strip=True)
            else:
                for script in soup(["script", "style", "nav", "footer", "header"]):
                    script.extract()
                text = soup.get_text(separator='\n\n', strip=True)

            return text[:10000]

        except Exception as e:
            logger.error(f"Extraction failed for {url}: {e}")
            return f"Error extracting content: {e}"

    async def translate_content(self, text: str, target_language: str) -> str:
        """Translate the text to the target language using Gemini."""
        template = f"""You are a professional translator.
Translate the following academic/technical text into {target_language}.
Maintain the original technical meaning and tone.

Text:
{text}
"""
        translated = await generate_text(template, temperature=0.2)
        if not translated:
            return "[Error: translation unavailable] Unable to perform translation."
        return translated

    async def search_only(self, query: str, limit: int = 10) -> list:
        """Search arXiv and Semantic Scholar and return a structured list."""
        try:
            logger.info("Performing academic search with query: %s", query)
            return await academic_search.search(query, limit=limit)
        except Exception as e:
            logger.error(f"Academic search failed: {e}")
            return []

    async def process_request(self, query: str, target_language: str) -> Dict[str, Any]:
        """Search → extract → translate (used by /api/research/process)."""
        results = await self.search_only(query, limit=1)
        if not results:
            return {"error": "No results found"}

        top_result = results[0]
        url = top_result.get('link')
        title = top_result.get('title')
        snippet = top_result.get('snippet')

        extracted_text = await self.extract_content(url)
        translated_text = await self.translate_content(extracted_text, target_language)

        return {
            "query": query,
            "title": title,
            "url": url,
            "snippet": snippet,
            "original_content_preview": extracted_text[:500] + "...",
            "translated_content": translated_text
        }

    async def translate_article(self, url: str, target_language: str) -> Dict[str, Any]:
        """Extract content from a specific URL and translate it."""
        extracted_text = await self.extract_content(url)
        translated_text = await self.translate_content(extracted_text, target_language)
        return {
            "url": url,
            "original_content_preview": extracted_text[:500] + "...",
            "translated_content": translated_text
        }

    async def generate_multilingual_queries(self, topic: str, target_languages: list = None) -> Dict[str, str]:
        """Translate the search topic into multiple languages to find global sources."""
        if not settings.GOOGLE_API_KEY:
            return {"English": topic}

        if target_languages is None:
            target_languages = [
                "Chinese", "Russian", "French", "German", "Spanish",
                "Japanese", "Arabic", "Hindi", "Portuguese"
            ]

        try:
            prompt = f"""
            Translate the research topic "{topic}" into the following languages: {', '.join(target_languages)}.
            Return ONLY a JSON object where keys are language names (in English) and values are the translated topic.
            Include the original English topic with key "English".
            Example: {{"English": "Nuclear Energy", "Spanish": "Energía Nuclear", ...}}
            """
            content = await generate_text(prompt, temperature=0.3)
            if not content:
                return {"English": topic}
            content = content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            queries = json.loads(content)
            if not isinstance(queries, dict) or not queries:
                return {"English": topic}
            queries.setdefault("English", topic)
            return queries
        except Exception as e:
            logger.error(f"Multilingual query generation failed: {e}", exc_info=True)
            return {"English": topic}

    async def translate_results(self, results: list, target_language: str) -> list:
        """Batch-translate titles/snippets back to the user's preferred language."""
        if not settings.GOOGLE_API_KEY or not results:
            return results

        processed_results = []
        try:
            minified_results = [{"id": i, "t": r['title'], "s": r['snippet']} for i, r in enumerate(results)]
            prompt = f"""
            You are a translator. Translate the 't' (title) and 's' (snippet) values in the following JSON to {target_language}.
            Return ONLY the valid JSON list. Do not change structure or IDs.

            JSON:
            {json.dumps(minified_results, ensure_ascii=False)}
            """
            content = await generate_text(prompt, temperature=0.1)
            if not content:
                return results
            content = content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            translated_minified = json.loads(content)
            result_map = {item['id']: item for item in translated_minified}

            for i, res in enumerate(results):
                if i in result_map:
                    res['original_title'] = res.get('title')
                    res['original_snippet'] = res.get('snippet')
                    if result_map[i].get('t'):
                        res['title'] = result_map[i].get('t')
                    if result_map[i].get('s'):
                        res['snippet'] = result_map[i].get('s')
                    res['original_language_source'] = res.get('source_language', 'Unknown')
                    res['is_translated'] = True
                    res['translation_target'] = target_language

                if 'id' not in res:
                    res['id'] = hashlib.md5(res.get('link', '').encode()).hexdigest()

                processed_results.append(res)

            return processed_results

        except Exception as e:
            logger.error(f"Result batch translation failed: {e}")
            return results

    async def global_search(
        self,
        query: str,
        user_language: str = "English",
        offset: int = 0,
        limit: int = 20,
        use_ranking: bool = True,
        lambda_param: float = 0.65,
        translate: bool = True,
    ) -> list:
        """
        Comprehensive global search pipeline:
        1. Generate queries in 10+ languages (Gemini)
        2. Run parallel arXiv + Semantic Scholar searches
        3. Interleave + deduplicate
        4. [ML] HybridRanker (HMDR) — Semantic similarity + MMR diversity,
           applied to the whole candidate set
           lambda_param controls the Relevance ↔ Diversity balance:
           1.0 = pure semantic relevance | 0.0 = pure diversity
        5. Paginate the ranked candidates (offset/limit)
        6. Translate the requested page to user language (Gemini batch)
        7. [ML] TopicClusterer — KMeans on embeddings + LLM labels
        8. [ML] Keyword extraction — TF-IDF (local)

        Every stage has a wall-clock ceiling and the CPU-bound ones run in a
        worker thread, so a slow source, a throttled embedding quota or a stalled
        model costs that stage its result instead of costing the request its
        response. `translate=False` skips step 6 for callers that only need the
        aggregate view (the insights endpoint).
        """
        # Step 1: Generate multilingual queries
        logger.info(f"Generating multilingual queries for: {query}")
        try:
            queries_map = await asyncio.wait_for(
                self.generate_multilingual_queries(query), timeout=QUERY_BUDGET_SECONDS
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Query expansion exceeded %.0fs — searching English only", QUERY_BUDGET_SECONDS
            )
            queries_map = {"English": query}
        logger.info(f"Queries generated: {list(queries_map.keys())}")

        # Step 2: Parallel academic searches (arXiv + Semantic Scholar)
        async def run_lang_search(lang, q):
            try:
                results = await asyncio.wait_for(
                    academic_search.search(q, limit=PER_LANGUAGE_RESULTS),
                    timeout=SEARCH_BUDGET_SECONDS,
                )
                for r in results:
                    r['source_language'] = lang
                logger.info("Search for %s returned %d papers", lang, len(results))
                return results
            except asyncio.TimeoutError:
                logger.warning(
                    "Search for %s exceeded %.0fs — continuing without it",
                    lang,
                    SEARCH_BUDGET_SECONDS,
                )
                return []
            except Exception as e:
                logger.error(f"Search failed for {lang}: {e}")
                return []

        tasks = [run_lang_search(lang, q) for lang, q in queries_map.items()]
        results_lists = await asyncio.gather(*tasks)

        # Step 3: Interleave for diversity + deduplicate
        interleaved = [
            x for x in itertools.chain.from_iterable(itertools.zip_longest(*results_lists))
            if x is not None
        ]
        seen_links = set()
        unique_results = []
        for r in interleaved:
            if r['link'] not in seen_links:
                seen_links.add(r['link'])
                unique_results.append(r)

        if not unique_results:
            return []

        # Step 4: ML — HybridRanker / HMDR (MMR + Semantic Similarity)
        # Rank the full candidate set, then paginate. MMR has to pick the best
        # `limit` papers out of every candidate, so slicing first would only
        # reorder the page the search engines happened to return first.
        ranked_results = unique_results
        if use_ranking:
            try:
                from app.services.ranking_service import hybrid_ranker
                candidates = unique_results[:MAX_RANK_CANDIDATES]
                logger.info(
                    "Running HMDR (Hybrid Multilingual Diversity-Aware Ranking) over %d of %d candidates | lambda=%.2f",
                    len(candidates),
                    len(unique_results),
                    lambda_param
                )
                # Vectorising and MMR are CPU-bound and the embedding call is
                # blocking, so they run in a worker thread: the event loop stays
                # free to answer every other request while this one ranks.
                ranked_results = await asyncio.to_thread(
                    hybrid_ranker.rank,
                    query=query,
                    papers=candidates,
                    lambda_param=lambda_param,
                )
                logger.info("HMDR ranking complete.")
            except Exception as e:
                logger.error(f"Ranking failed (non-fatal): {e}", exc_info=True)

        # Step 5: Paginate the ranked candidates
        if offset >= len(ranked_results):
            return []
        page = ranked_results[offset: offset + limit]

        # Step 6: Translate the requested page to user language
        translated = page
        if translate:
            try:
                translated = await asyncio.wait_for(
                    self.translate_results(page, user_language),
                    timeout=TRANSLATE_BUDGET_SECONDS,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "Translation exceeded %.0fs — returning the page untranslated",
                    TRANSLATE_BUDGET_SECONDS,
                )
                translated = page

        # Step 7: ML — Topic Clustering
        if translated:
            try:
                from app.services.clustering_service import topic_clusterer
                logger.info("Running topic clustering...")
                translated = await asyncio.to_thread(topic_clusterer.cluster, translated)
                logger.info("Clustering complete.")
            except Exception as e:
                logger.error(f"Clustering failed (non-fatal): {e}", exc_info=True)

        # Step 8: ML — Keyword Extraction (TF-IDF, local)
        if translated:
            try:
                from app.services.nlp_service import nlp_service
                translated = await nlp_service.batch_enrich(translated, summarize=False)
            except Exception as e:
                logger.error(f"Keyword extraction failed (non-fatal): {e}", exc_info=True)

        return translated


research_agent = ResearchAgent()
