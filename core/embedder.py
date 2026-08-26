"""
Embedding layer using HuggingFace sentence-transformers (free, local).
Model: sentence-transformers/all-MiniLM-L6-v2
  - 384-dim embeddings
  - ~80MB, fast CPU inference
  - Strong semantic similarity performance
"""

from sentence_transformers import SentenceTransformer
from config.settings import settings
import logging

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self):
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self._model = SentenceTransformer(settings.embedding_model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, returns list of float vectors."""
        if not texts:
            return []
        vectors = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
