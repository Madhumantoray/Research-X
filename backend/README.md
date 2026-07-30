# Research-X Backend API

FastAPI backend for Research Paper Discovery system with integration to multiple academic paper sources.

## Architecture

- **Framework**: FastAPI with async/await support
- **Database**: MongoDB with Motor async driver
- **External APIs**: Semantic Scholar, CORE, arXiv
- **NLP**: Language detection and translation services

## Project Structure

```
backend/
├── app/
│   ├── main.py                 # FastAPI app entry point
│   ├── core/
│   │   ├── config.py          # Configuration management
│   │   └── logging.py         # Logging setup
│   ├── routers/
│   │   ├── health.py          # Health check endpoints
│   │   └── search.py          # Paper search endpoints
│   ├── services/
│   │   ├── semantic_scholar.py # Semantic Scholar integration
│   │   ├── translation.py      # Translation service
│   │   └── language_detection.py # Language detection
│   ├── models/
│   │   └── paper.py           # Paper data models
│   ├── utils/
│   │   └── http.py            # HTTP utilities
│   └── db/
│       └── mongodb.py         # MongoDB connection
├── requirements.txt
└── README.md
```

## Setup

### Prerequisites
- Python 3.9+
- MongoDB
- API Keys (Semantic Scholar, CORE, etc.)

### Installation

1. Create virtual environment:
```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create `.env` file:
```
DEBUG=True
MONGODB_URL=mongodb://localhost:27017
SEMANTIC_SCHOLAR_API_KEY=your_key_here
CORE_API_KEY=your_key_here
```

4. Run the server:
```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

- `GET /health` - Health check
- `POST /api/search/` - Global multilingual search with HMDR ranking
- `GET /api/search/suggestions` - Search suggestions
- `GET /api/search/trending` - Trending search topics
- `POST /api/insights/analyze` - NLP insights on papers
- `POST /api/insights/cluster` - Cluster papers into topics
- `POST /api/insights/embeddings` - Generate embeddings

## Documentation

Once running, visit `http://localhost:8000/docs` for interactive Swagger documentation.
