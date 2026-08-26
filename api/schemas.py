from pydantic import BaseModel, Field
from typing import Optional


class IngestFileRequest(BaseModel):
    file_path: str = Field(..., description="Absolute or relative path to the file to ingest")


class IngestDirRequest(BaseModel):
    dir_path: str = Field(..., description="Path to directory to recursively ingest")


class QueryRequest(BaseModel):
    question: str = Field(..., description="Natural language question to answer")
    top_k: Optional[int] = Field(None, description="Number of chunks to retrieve (default from settings)")
    source_filter: Optional[str] = Field(None, description="Filter results by source file path")


class ChunkResult(BaseModel):
    text: str
    metadata: dict
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[ChunkResult]


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    files: Optional[list[str]] = None
    errors: Optional[list[dict]] = None


class StatsResponse(BaseModel):
    total_chunks: int
    collection: str
    embedding_model: str
    llm_model: str
