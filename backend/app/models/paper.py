from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class Author(BaseModel):
    id: Optional[str] = None
    name: str
    affiliation: Optional[str] = None

class Paper(BaseModel):
    id: str
    title: str
    authors: List[Author]
    abstract: Optional[str] = None
    url: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    venue: Optional[str] = None
    citations: int = Field(default=0)
    influential_citations: int = Field(default=0)
    original_language: str = Field(default="en")
    translated_title: Optional[str] = None
    translated_abstract: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

class PaperInDB(Paper):
    pass
