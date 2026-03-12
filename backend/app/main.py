from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.logging import setup_logging
from app.routers import health, search, research

# Setup logging
setup_logging()

app = FastAPI(
    title="Research-X API",
    description="Backend API for Research Paper Discovery",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
# Include the research search router under the "/api/search" prefix
# Make sure it appears in the OpenAPI docs
app.include_router(health.router, tags=["health"])
app.include_router(search.router, prefix="/api/search", tags=["search"])
app.include_router(research.router, prefix="/api/research", tags=["research"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
