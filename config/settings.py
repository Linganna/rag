from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # Embedding model (HuggingFace, free, local)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # LLM model (HuggingFace, free, local)
    llm_model: str = "google/flan-t5-base"

    # ChromaDB local persistence path
    chroma_persist_dir: str = "./chroma_db"

    # Collection name in ChromaDB
    chroma_collection: str = "rag_documents"

    # Chunking config
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Retrieval config
    top_k: int = 5

    # Files to watch/index
    files_dir: str = "./files"

    # API config
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
