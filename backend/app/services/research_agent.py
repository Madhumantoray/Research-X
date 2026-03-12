import logging
from typing import Optional, Dict, Any

from bs4 import BeautifulSoup
import requests
from langchain_community.tools import DuckDuckGoSearchRun
# from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.config import settings

logger = logging.getLogger(__name__)

class ResearchAgent:
    def __init__(self):
        self.search = DuckDuckGoSearchRun()
        self.llm = None
        if settings.GOOGLE_API_KEY:
            logger.info(f"ResearchAgent initialized with Google API Key: {settings.GOOGLE_API_KEY[:5]}...")
            self.llm = ChatGoogleGenerativeAI(
                google_api_key=settings.GOOGLE_API_KEY, 
                model="gemini-2.0-flash", # Updated to a potentially more stable model if available, or keep existing
                temperature=0.3,
                convert_system_message_to_human=True
            )
        else:
            logger.error("GOOGLE_API_KEY NOT FOUND in settings! Multilingual features will be disabled.")

    async def search_articles(self, query: str) -> str:
        """
        Search for articles using DuckDuckGo.
        Returns the raw result string.
        """
        try:
            # Run the search synchronously (DuckDuckGoSearchRun is sync)
            # In a real async app, run_in_executor might be better, but acceptable for now.
            results = self.search.run(query)
            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return "No results found due to error."

    async def extract_content(self, url: str) -> str:
        """
        Extract main text content from a given URL using BeautifulSoup.
        """
        try:
            # Use specific headers to avoid being blocked by some sites
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code != 200:
                return f"Failed to fetch content. Status code: {resp.status_code}"
            
            soup = BeautifulSoup(resp.content, 'html.parser')
            
            # Simple heuristic to find main article content
            # Try to find common article tags
            article = soup.find('article')
            if article:
                text = article.get_text(separator='\n\n', strip=True)
            else:
                # Fallback to body content, maybe prioritized
                # Remove scripts and styles
                for script in soup(["script", "style", "nav", "footer", "header"]):
                    script.extract()
                text = soup.get_text(separator='\n\n', strip=True)
            
            # Limit content length to avoid token limits (rudimentary)
            return text[:10000] # First 10k chars
            
        except Exception as e:
            logger.error(f"Extraction failed for {url}: {e}")
            return f"Error extracting content: {e}"

    async def translate_content(self, text: str, target_language: str) -> str:
        """
        Translate the text to the target language using LLM.
        """
        if not self.llm:
            return "[Error: Missing Google API Key] Unable to perform translation."

        try:
            template = """You are a professional translator. 
            Translate the following academic/technical text into {language}.
            Maintain the original technical meaning and tone.
            
            Text:
            {text}
            """
            prompt = ChatPromptTemplate.from_template(template)
            chain = prompt | self.llm | StrOutputParser()
            
            # Since invoke is sync in checking, try async invoke
            # LangChain LCEL supports ainvoke
            translated = await chain.ainvoke({"language": target_language, "text": text})
            return translated
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            return f"Error during translation: {e}"

    async def search_only(self, query: str, limit: int = 10) -> list:
        """
        Search for articles using DuckDuckGo and return structured list usually.
        """
        try:
            from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
            wrapper = DuckDuckGoSearchAPIWrapper()
            # Enforce academic context to mimic Google Scholar results and avoid wikipedia
            academic_query = f"{query} academic research paper -site:wikipedia.org"
            logger.info(f"Performing academic search with query: {academic_query}")
            results = wrapper.results(academic_query, max_results=limit)
            return results
        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            return []

    async def process_request(self, query: str, target_language: str) -> Dict[str, Any]:
        """
        Orchestration method:
        1. Search using DuckDuckGo
        2. Extract content from the first result
        3. Translate content
        """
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
        """
        Extract content from a specific URL and translate it.
        """
        extracted_text = await self.extract_content(url)
        translated_text = await self.translate_content(extracted_text, target_language)
        
        return {
            "url": url,
            "original_content_preview": extracted_text[:500] + "...",
            "translated_content": translated_text
        }

    async def generate_multilingual_queries(self, topic: str, target_languages: list = None) -> Dict[str, str]:
        """
        Translate the search topic into multiple languages to find global sources.
        """
        if not self.llm:
            return {"en": topic}
            
        if target_languages is None:
            # Major research languages: English, Chinese, Russian, French, German, Spanish, Japanese, Arabic, Hindi, Portuguese
            target_languages = ["Chinese", "Russian", "French", "German", "Spanish", "Japanese", "Arabic", "Hindi", "Portuguese"]

        try:
            # Fast batch translation
            prompt = f"""
            Translate the research topic "{topic}" into the following languages: {', '.join(target_languages)}.
            Return ONLY a JSON object where keys are language names (in English) and values are the translated topic.
            Include the original English topic with key "English".
            Example: {{"English": "Nuclear Energy", "Spanish": "Energía Nuclear", ...}}
            """
            response = await self.llm.ainvoke(prompt)
            # Parse JSON from response content
            content = response.content.strip()
            # Cleanup markdown code blocks if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
                
            import json
            queries = json.loads(content)
            return queries
        except Exception as e:
            logger.error(f"Multilingual query generation failed: {e}", exc_info=True)
            return {"English": topic}

    async def translate_results(self, results: list, target_language: str) -> list:
        """
        Translate structured search results (titles/snippets) back to the user's target language.
        """
        if not self.llm or not results:
            return results
            
        # Optimization: process in batches of 10 to avoid token limits or timeouts
        processed_results = []
        
        try:
            import json
            # Minimal payload for translation
            minified_results = [{"id": i, "t": r['title'], "s": r['snippet']} for i, r in enumerate(results)]
            
            prompt = f"""
            You are a translator. Translate the 't' (title) and 's' (snippet) values in the following JSON to {target_language}.
            Return ONLY the valid JSON list. Do not change structure or IDs.
            
            JSON:
            {json.dumps(minified_results, ensure_ascii=False)}
            """
            
            response = await self.llm.ainvoke(prompt)
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
                
            translated_minified = json.loads(content)
            
            # Map back
            result_map = {item['id']: item for item in translated_minified}
            
            for i, res in enumerate(results):
                if i in result_map:
                    # Preserve original metadata
                    res['original_title'] = res.get('title')
                    res['original_snippet'] = res.get('snippet')
                    
                    # Update with translated checks
                    if result_map[i].get('t'):
                        res['title'] = result_map[i].get('t')
                    if result_map[i].get('s'):
                        res['snippet'] = result_map[i].get('s')
                        
                    res['original_language_source'] = res.get('source_language', 'Unknown')
                    res['is_translated'] = True
                    res['translation_target'] = target_language
                
                # Ensure ID is present and unique
                if 'id' not in res:
                    import hashlib
                    # Create deterministic ID from link
                    res['id'] = hashlib.md5(res.get('link', '').encode()).hexdigest()
                    
                processed_results.append(res)
                
            return processed_results
            
        except Exception as e:
            logger.error(f"Result batch translation failed: {e}")
            return results

    async def global_search(self, query: str, user_language: str = "English", offset: int = 0, limit: int = 20) -> list:
        """
        Perform a comprehensive global search:
        1. Generate queries in 10+ languages.
        2. Run parallel searches (fetching enough to cover the offset).
        3. Aggregate, slice for pagination, and translate ONLY the specific page results.
        
        Note: Re-running search for every page is inefficient but necessary without a cache. 
        We rely on the speed of the Flash model and parallel DDG.
        """
        # 1. Generate Queries
        logger.info(f"Generating multilingual queries for: {query}")
        queries_map = await self.generate_multilingual_queries(query)
        logger.info(f"Queries generated: {queries_map}")
        
        # 2. Parallel Search
        # We need enough results to cover offset+limit. 
        # With 10 languages, if we need item 20, grabbing 4 per lang = 40 total.
        # If we need item 100, grabbing 10 per lang = 100.
        # Heuristic: limit_per_lang = (offset + limit) // len(queries_map) + 2
        # But queries_map size varies. Let's aim high.
        # User requested support for ~100 pages * 10 results = 1000 items.
        # With 10 languages, ~100 results per language.
        limit_per_lang = 100 # Attempt to fetch deep results
        
        from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
        import asyncio
        
        wrapper = DuckDuckGoSearchAPIWrapper()
        
        async def run_lang_search(lang, q):
            try:
                search_q = f"{q}" # Keep simple for global breadth, filtering happens earlier or implicitly
                # Note: previously we added -site:wikipedia.org, we can keep it if desired
                search_q += " -site:wikipedia.org" 
                
                # Run in thread executor because wrapper is sync
                loop = asyncio.get_event_loop()
                results = await loop.run_in_executor(None, lambda: wrapper.results(search_q, max_results=limit_per_lang))
                
                # Tag results
                for r in results:
                    r['source_language'] = lang
                return results
            except Exception as e:
                logger.error(f"Search failed for {lang}: {e}")
                return []

        tasks = [run_lang_search(lang, q) for lang, q in queries_map.items()]
        results_lists = await asyncio.gather(*tasks)
        
        # Interleave to ensure diversity on first page
        import itertools
        # results_lists is [[E1, E2...], [S1, S2...]]
        # zip_longest gives (E1, S1), (E2, S2)...
        # chain flattens them
        interleaved = [x for x in itertools.chain.from_iterable(itertools.zip_longest(*results_lists)) if x is not None]
        
        # Flatten (previously naive)
        all_results = interleaved
        
        # Deduplicate
        seen_links = set()
        unique_results = []
        for r in all_results:
            if r['link'] not in seen_links:
                seen_links.add(r['link'])
                unique_results.append(r)
        
        # 3. Pagination Slice
        # Handle cases where offset is out of bounds
        if offset >= len(unique_results):
            return []
            
        paginated_slice = unique_results[offset : offset + limit]
        
        # 4. Translate Findings
        final_results = await self.translate_results(paginated_slice, user_language)
        
        return final_results

research_agent = ResearchAgent()

