"""
RAG API routes:
  POST /ingest/file      - index a single file
  POST /ingest/directory - index all files in a directory
  POST /query            - ask a question, get a grounded answer
  GET  /stats            - vector store stats
  DELETE /documents      - remove a file's chunks
"""

from fastapi import APIRouter, Depends, HTTPException
from api.schemas import (
    IngestFileRequest, IngestDirRequest, QueryRequest,
    QueryResponse, IngestResponse, StatsResponse, ChunkResult,
)
from api.dependencies import get_vector_store, get_generator, get_pipeline
from core.vector_store import VectorStore
from core.generator import Generator
from ingestion.pipeline import IngestionPipeline
from config.settings import settings

router = APIRouter()


@router.post("/ingest/file", response_model=IngestResponse)
def ingest_file(
    req: IngestFileRequest,
    pipeline: IngestionPipeline = Depends(get_pipeline),
):
    try:
        count = pipeline.ingest_file(req.file_path)
        return IngestResponse(status="success", chunks_indexed=count)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/directory", response_model=IngestResponse)
def ingest_directory(
    req: IngestDirRequest,
    pipeline: IngestionPipeline = Depends(get_pipeline),
):
    try:
        result = pipeline.ingest_directory(req.dir_path)
        return IngestResponse(
            status="success",
            chunks_indexed=result["indexed"],
            files=result["files"],
            errors=result["errors"] or None,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query", response_model=QueryResponse)
def query(
    req: QueryRequest,
    store: VectorStore = Depends(get_vector_store),
    generator: Generator = Depends(get_generator),
):
    where_filter = {"source": req.source_filter} if req.source_filter else None

    chunks = store.query(
        query_text=req.question,
        top_k=req.top_k,
        where=where_filter,
    )

    answer = generator.generate(question=req.question, context_chunks=chunks)

    return QueryResponse(
        question=req.question,
        answer=answer,
        sources=[ChunkResult(**c) for c in chunks],
    )


@router.get("/stats", response_model=StatsResponse)
def stats(store: VectorStore = Depends(get_vector_store)):
    return StatsResponse(
        total_chunks=store.count(),
        collection=settings.chroma_collection,
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
    )


@router.delete("/documents")
def delete_document(
    source_path: str,
    store: VectorStore = Depends(get_vector_store),
):
    store.delete_by_source(source_path)
    return {"status": "deleted", "source": source_path}
