"""
Vector store layer using ChromaDB (free, local, no server required).
ChromaDB is the best local-first vector DB:
  - Persistent storage on disk
  - Built-in metadata filtering
  - Fast ANN search (HNSW index)
  - No external services needed
"""

import chromadb
from chromadb.config import Settings as ChromaSettings
from config.settings import settings
from core.embedder import Embedder
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},  # cosine similarity for text
        )
        logger.info(f"ChromaDB ready at '{settings.chroma_persist_dir}' | collection='{settings.chroma_collection}'")

    def add_documents(self, chunks: list[dict]) -> None:
        """
        Add chunks to the vector store.
        Each chunk: {"id": str, "text": str, "metadata": dict}
        """
        if not chunks:
            return

        ids = [c["id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [c.get("metadata", {}) for c in chunks]
        embeddings = self._embedder.embed(texts)

        # Upsert to avoid duplicates on re-indexing
        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info(f"Upserted {len(chunks)} chunks into vector store")

    def query(self, query_text: str, top_k: int = None, where: Optional[dict] = None) -> list[dict]:
        """
        Retrieve top_k most relevant chunks for a query.
        Returns list of {"text": str, "metadata": dict, "score": float}
        """
        k = top_k or settings.top_k
        query_embedding = self._embedder.embed_one(query_text)

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        return [
            {
                "text": doc,
                "metadata": meta,
                "score": round(1 - dist, 4),  # cosine similarity from distance
            }
            for doc, meta, dist in zip(docs, metas, distances)
        ]

    def delete_by_source(self, source_path: str) -> None:
        """Remove all chunks from a specific file source."""
        self._collection.delete(where={"source": source_path})
        logger.info(f"Deleted chunks for source: {source_path}")

    def count(self) -> int:
        return self._collection.count()
