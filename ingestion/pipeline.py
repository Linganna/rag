"""
Ingestion pipeline: load → chunk → embed → store.
Handles single files and full directory scans.
"""

import hashlib
import logging
from pathlib import Path

from ingestion.loaders import load_file
from ingestion.chunker import Chunker
from core.vector_store import VectorStore

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".csv", ".json", ".py", ".js", ".ts", ".html"}


class IngestionPipeline:
    def __init__(self, vector_store: VectorStore):
        self._store = vector_store
        self._chunker = Chunker()

    def ingest_file(self, file_path: str) -> int:
        """
        Ingest a single file. Returns number of chunks indexed.
        Re-indexing a file will replace its old chunks (upsert).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        logger.info(f"Ingesting: {file_path}")

        # Load raw text
        text = load_file(file_path)
        if not text.strip():
            logger.warning(f"Empty content in {file_path}, skipping")
            return 0

        # Split into chunks
        chunks_text = self._chunker.split(text)

        # Build chunk records with stable IDs based on content hash
        chunks = []
        for i, chunk_text in enumerate(chunks_text):
            chunk_id = _make_id(file_path, i, chunk_text)
            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "source": str(path.resolve()),
                    "filename": path.name,
                    "chunk_index": i,
                    "total_chunks": len(chunks_text),
                },
            })

        # Remove old chunks for this file before upserting new ones
        self._store.delete_by_source(str(path.resolve()))
        self._store.add_documents(chunks)

        logger.info(f"Indexed {len(chunks)} chunks from {path.name}")
        return len(chunks)

    def ingest_directory(self, dir_path: str) -> dict:
        """
        Recursively ingest all supported files in a directory.
        Returns summary: {"indexed": int, "files": list, "errors": list}
        """
        root = Path(dir_path)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        results = {"indexed": 0, "files": [], "errors": []}

        for file_path in root.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    count = self.ingest_file(str(file_path))
                    results["indexed"] += count
                    results["files"].append(str(file_path))
                except Exception as e:
                    logger.error(f"Error ingesting {file_path}: {e}")
                    results["errors"].append({"file": str(file_path), "error": str(e)})

        return results


def _make_id(file_path: str, chunk_index: int, text: str) -> str:
    """Generate a stable unique ID for a chunk."""
    content = f"{file_path}::{chunk_index}::{text[:64]}"
    return hashlib.md5(content.encode()).hexdigest()
