import json
import time
import asyncio
import os
import sys
from collections import Counter
import matplotlib.pyplot as plt

# Ensure app imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.services.research_agent import research_agent

TEST_MODE = True # Set to False to run all 30 queries

async def run_baseline_en(query):
    # Monolingual baseline
    results = await research_agent.search_only(query, limit=20)
    return [{"url": r.get("link"), "language": "en", "title": r.get("title")} for r in results]

async def run_baseline_translated(query):
    # Translate query to 3 languages, search, but NO ML ranking/clustering
    queries = await research_agent.generate_multilingual_queries(query, ["Spanish", "Chinese", "German"])
    all_results = []
    for lang, q in queries.items():
        results = await research_agent.search_only(q, limit=10)
        for r in results:
            all_results.append({"url": r.get("link"), "language": lang, "title": r.get("title")})
    return all_results

async def run_full_system(query):
    # The true Research-X pipeline (Hybrid Ranker)
    results = await research_agent.global_search(query, "en", limit=20, use_ranking=True)
    return [{"url": r.get("url") or r.get("link", ""), "language": r.get("source_language", "unknown"), "title": r.get("title")} for r in results]

async def gemini_rate(query, title):
    if not research_agent.llm:
        return 0.5
    try:
        prompt = f"Rate the relevance of the paper title '{title}' to the query '{query}' on a scale of 0.0 to 1.0. Output ONLY the number."
        resp = await research_agent.llm.ainvoke(prompt)
        return float(resp.content.strip())
    except Exception:
        return 0.5

async def evaluate_query(query):
    print(f"Evaluating: {query}")
    
    # 1. Baseline EN
    t0 = time.time()
    res_en = await run_baseline_en(query)
    lat_en = time.time() - t0
    
    # 2. Baseline Translated
    t1 = time.time()
    res_tr = await run_baseline_translated(query)
    lat_tr = time.time() - t1
    
    # 3. Full System
    t2 = time.time()
    res_full = await run_full_system(query)
    lat_full = time.time() - t2
    
    # Metrics
    en_urls = set(r["url"] for r in res_en if r["url"])
    full_urls = set(r["url"] for r in res_full if r["url"])
    
    # Novelty: % of full system results not in baseline
    novelty = len(full_urls - en_urls) / max(1, len(full_urls))
    
    # Diversity: unique languages
    div_en = len(set(r["language"] for r in res_en))
    div_full = len(set(r["language"] for r in res_full))
    
    # Cross-Lingual Gain: non-english useful papers
    non_en_full = len([r for r in res_full if r["language"].lower() != "en"])
    non_en_base = len([r for r in res_en if r["language"].lower() != "en"])
    gain = non_en_full - non_en_base
    
    # Relevance
    rel_full = sum(await asyncio.gather(*[gemini_rate(query, r["title"]) for r in res_full[:5]])) / 5 if res_full else 0
    rel_en = sum(await asyncio.gather(*[gemini_rate(query, r["title"]) for r in res_en[:5]])) / 5 if res_en else 0

    return {
        "query": query,
        "lat_en": lat_en, "lat_full": lat_full,
        "div_en": div_en, "div_full": div_full,
        "novelty": novelty,
        "gain": gain,
        "rel_en": rel_en, "rel_full": rel_full
    }

async def main():
    print(f"Starting experiments... TEST_MODE={TEST_MODE}")
    with open("dataset.json", "r") as f:
        queries = json.load(f)
    
    if TEST_MODE:
        queries = queries[:3]
        
    results = []
    for q in queries:
        r = await evaluate_query(q)
        results.append(r)
        
    # Aggregate
    avg_div_en = sum(r["div_en"] for r in results) / len(results)
    avg_div_full = sum(r["div_full"] for r in results) / len(results)
    avg_rel_en = sum(r["rel_en"] for r in results) / len(results)
    avg_rel_full = sum(r["rel_full"] for r in results) / len(results)
    avg_lat_en = sum(r["lat_en"] for r in results) / len(results)
    avg_lat_full = sum(r["lat_full"] for r in results) / len(results)
    
    print("\n--- RESULTS ---")
    print(f"Diversity: Baseline={avg_div_en:.2f} | Full={avg_div_full:.2f}")
    print(f"Relevance: Baseline={avg_rel_en:.2f} | Full={avg_rel_full:.2f}")
    print(f"Latency: Baseline={avg_lat_en:.2f}s | Full={avg_lat_full:.2f}s")
    
    # Graphs
    plt.figure(figsize=(6,4))
    plt.bar(["Baseline (EN)", "Research-X (Full)"], [avg_div_en, avg_div_full], color=["gray", "blue"])
    plt.title("Language Diversity (Unique Languages)")
    plt.ylabel("Languages")
    plt.savefig("languages_vs_diversity.png")
    
    plt.figure(figsize=(6,4))
    plt.bar(["Baseline (EN)", "Research-X (Full)"], [avg_rel_en, avg_rel_full], color=["gray", "green"])
    plt.title("Relevance Score (LLM-as-a-judge)")
    plt.ylabel("Score (0-1)")
    plt.savefig("ranking_vs_relevance.png")
    
    plt.figure(figsize=(6,4))
    plt.bar(["Baseline (EN)", "Research-X (Full)"], [avg_lat_en, avg_lat_full], color=["gray", "red"])
    plt.title("Latency vs Performance")
    plt.ylabel("Seconds")
    plt.savefig("latency_vs_performance.png")
    
    print("Graphs saved.")

if __name__ == "__main__":
    asyncio.run(main())
