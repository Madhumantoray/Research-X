# Research-X

[![CI](https://github.com/Madhumantoray/Research-X/actions/workflows/ci.yml/badge.svg)](https://github.com/Madhumantoray/Research-X/actions/workflows/ci.yml)

**[Live app: research-x-mocha.vercel.app](https://research-x-mocha.vercel.app)** - search in any of ten languages, with ranking and topic clustering, running on Vercel with the API on Render.

Multilingual academic paper discovery. Research-X takes one English query, expands it into several languages with an LLM, searches in parallel, and re-ranks the combined results so you see relevant papers from different languages and sources instead of near-duplicates.

Full write-up of the method: [PAPER.md](PAPER.md)

## Where to look first

- `backend/app/services/ranking_service.py` - the re-ranker: semantic similarity combined with a Maximal Marginal Relevance penalty against results already picked.
- `backend/app/services/research_agent.py` - the multi-step research flow over search results.
- `backend/tests/test_ranking.py` - ranking behaviour tested with fixed embedding vectors, so it runs without calling the embedding API.
- `PAPER.md` - the method, the experiment results and the limitations in full.

## How it works

1. **Multilingual query generation.** Gemini (`gemini-3.8-flash`) produces equivalent queries in other languages.
2. **Parallel search.** The queries run concurrently in ten languages against three free academic APIs: arXiv, OpenAlex and Crossref. Results are merged and de-duplicated. OpenAlex and Crossref carry works in their original language, so non-English queries find real papers rather than nothing.
3. **Embeddings.** Titles and snippets are embedded with Gemini's embedding model (`gemini-embedding-001`), which covers 100+ languages, so non-English titles are compared in the same vector space as the query. The embeddings are fetched over HTTP; nothing runs locally.
4. **Hybrid ranking.** `HybridRanker` ranks the whole candidate set, combining semantic similarity to the query with a Maximal Marginal Relevance diversity penalty:
   `score = lambda * sim(query, doc) - (1 - lambda) * max sim(doc, already selected)`
   Default `lambda = 0.65`, adjustable per request (`lambda_param`). Ranking runs on the retrieved titles and snippets, before translation.
5. **Pagination and translation.** The ranked list is paginated with `offset`/`limit`, and that page is translated into the requested language with Gemini.
6. **Topic clustering.** KMeans on the embeddings, TF-IDF keywords per cluster, Gemini-generated cluster labels.
7. **Explainability.** When `DEBUG_RANKING=True`, responses include semantic score, diversity score, a confidence band and a short reason per result.

## Tech stack

- Backend: Python 3.11, FastAPI, Uvicorn/Gunicorn, Google Gemini (generation and embeddings over REST), scikit-learn, Redis (falls back to in-memory fakeredis), slowapi rate limiting (60 requests/min per IP)
- Frontend: Next.js, React, TypeScript, Tailwind CSS, Recharts
- Deploy config: `render.yaml` (backend on Render)

## Project structure

```
backend/
  app/
    main.py            FastAPI app, middleware, rate limiter, /api/metrics
    core/              config, logging, latency middleware
    routers/           search, research, insights, health
    services/          ranking, clustering, embedding, nlp, cache, research agent
  experiments/         experiment_runner.py, generate_graphs.py, test_dataset.json
  scripts/             run_experiments.py, dataset.json, test scripts
frontend/
  app/  components/  lib/  types/
PAPER.md
render.yaml
```

## Getting started

### Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # then fill in your keys
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### Tests

```bash
cd backend
pip install -r requirements-ci.txt
python -m pytest tests -q
```

`requirements-ci.txt` is the lean, pinned set the suite actually imports: the
ranking tests pass fixed embedding vectors and the pipeline tests use fake
search results, so nothing downloads the sentence-transformers model and
torch is not needed. `requirements-dev.txt` (`-r requirements.txt` plus pytest)
installs the full runtime, including the model, if you want it.

GitHub Actions runs the same backend suite plus a frontend lint and build on
every push and pull request (`.github/workflows/ci.yml`).

### Frontend

```bash
cd frontend
npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
npm run dev
```

Open http://localhost:3000

## Configuration

| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | Gemini (query translation, cluster labels, summaries) |
| `SEMANTIC_SCHOLAR_API_KEY`, `CORE_API_KEY` | Optional academic source keys |
| `MONGODB_URL` | MongoDB connection string (default `mongodb://localhost:27017`) |
| `CORS_ORIGINS` | Comma-separated allowed origins |
| `DEBUG_RANKING` | Include ranking scores and reasons in responses |

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/api/search/` | Multilingual search with ranking and clustering |
| POST | `/api/research/process` | Search and process a topic with the research agent |
| POST | `/api/research/translate-url` | Fetch and translate an article |
| POST | `/api/data/insights` | Insights for a query |
| POST | `/api/data/suggest` | Query suggestions |
| GET | `/api/metrics` | Service and model status |

## Experiments

`backend/experiments/experiment_runner.py` compares four variants (English-only, translated-to-English, multilingual without ranking, multilingual with HybridRanker) on diversity, relevance, novelty and latency, and reports mean, standard deviation, min and max. `backend/scripts/run_experiments.py` and `generate_graphs.py` produce the plots.

## Limitations

- Results depend on the coverage of the three academic sources (arXiv, OpenAlex, Crossref) and on Gemini translation quality. Coverage differs by field: arXiv skews to physics, maths and computer science.
- Semantic Scholar's public API is rate-limited without a key, so it is not queried by default.
- Relevance in the experiments is measured with embedding similarity or an LLM judge, not a human-labelled benchmark.
- Requires a Google API key: generation and embeddings both go through Gemini.
