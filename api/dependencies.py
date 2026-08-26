"""
Shared dependency injection for FastAPI.
Models are loaded once at startup (singleton pattern).
"""

from functools import lru_cache
from core.embedder import Embedder
from core.vector_store import VectorStore
from core.generator import Generator
from ingestion.pipeline import IngestionPipeline


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    return VectorStore(embedder=get_embedder())


@lru_cache(maxsize=1)
def get_generator() -> Generator:
    return Generator()


@lru_cache(maxsize=1)
def get_pipeline() -> IngestionPipeline:
    return IngestionPipeline(vector_store=get_vector_store())
