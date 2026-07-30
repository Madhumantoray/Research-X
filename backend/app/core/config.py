import os
from typing import List
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # App settings
    APP_NAME: str = "Research-X API"
    DEBUG: bool = os.getenv("DEBUG", "False") == "True"
    
    # Server settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    # CORS
    CORS_ORIGINS: List[str] = [
        origin.strip() 
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",") 
        if origin.strip()
    ]
    
    # Database
    MONGODB_URL: str = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
    DATABASE_NAME: str = "research_x"
    
    # External APIs
    SEMANTIC_SCHOLAR_API_KEY: str = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
    CORE_API_KEY: str = os.getenv("CORE_API_KEY", "")
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    ARXIV_API_URL: str = "http://export.arxiv.org/api/query"
    
    # NLP settings
    TRANSLATION_SERVICE: str = "google"  # or "huggingface"
    DEFAULT_LANGUAGE: str = "en"

    # Debug / ML Transparency
    DEBUG_RANKING: bool = os.getenv("DEBUG_RANKING", "True") == "True"
    """When True, exposes semantic_score, diversity_score, confidence, and reason
    fields in API responses. Set to False in strict production to hide internals."""
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
