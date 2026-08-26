# Local RAG Service

A fully local Retrieval-Augmented Generation service over your files.

## Stack

| Component | Choice | Why |
|-----------|--------|-----|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Free, fast, 384-dim, strong semantic search |
| Vector DB | ChromaDB | Free, local, persistent, no server required |
| LLM | `google/flan-t5-base` | Free, instruction-tuned, runs on CPU |
| API | FastAPI | Fast, async, auto OpenAPI docs |

## Architecture

```
User Query
    │
    ▼
[FastAPI API]
    │
    ├──► [Ingestion Pipeline]
    │         load → chunk → embed → ChromaDB
    │
    └──► [RAG Pipeline]
              embed query → ChromaDB retrieval → flan-t5 generation
```

## Setup

Requires Python 3.11. Python 3.14 is not yet supported by torch/sentence-transformers.

```bash
# 1. Create venv with Python 3.11
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install torch CPU-only first (avoids downloading the 2GB CUDA build)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install everything else
pip install -r requirements.txt
```

## Run

```bash
source .venv/bin/activate
uvicorn main:app --reload
```

API docs available at: http://localhost:8000/docs

## API Endpoints

### Health check
```bash
curl http://localhost:8000/health
```

### Index a file
```bash
curl -X POST http://localhost:8000/api/v1/ingest/file \
  -H "Content-Type: application/json" \
  -d '{"file_path": "/path/to/your/document.txt"}'
```

Re-ingesting a file automatically replaces its old chunks (upsert by content hash).

### Index a directory
```bash
curl -X POST http://localhost:8000/api/v1/ingest/directory \
  -H "Content-Type: application/json" \
  -d '{"dir_path": "/path/to/your/files"}'
```

Recursively indexes all supported files. Returns a summary with indexed chunk count, processed files, and any errors.

### Ask a question
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the document say about X?"}'
```

Optional fields:
- `top_k` — number of chunks to retrieve (defaults to `TOP_K` in settings, default `5`)
- `source_filter` — restrict retrieval to a specific source file path

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the document say about X?", "top_k": 3, "source_filter": "/path/to/file.txt"}'
```

Response includes the answer and the source chunks used to generate it.

### Check stats
```bash
curl http://localhost:8000/api/v1/stats
```

### Delete a document's chunks
```bash
curl -X DELETE "http://localhost:8000/api/v1/documents?source_path=/path/to/your/document.txt"
```

Removes all indexed chunks for the given source file.

## Supported File Types

`.txt`, `.md`, `.pdf`, `.docx`, `.csv`, `.json`, `.py`, `.js`, `.ts`, `.html`

## Chunking Strategy

Fixed-size chunking with overlap:
- chunk size: `512` characters
- overlap: `64` characters (~12% of chunk size)

Overlap preserves context across chunk boundaries so sentences split between chunks remain coherent for retrieval. Each chunk gets a stable MD5 ID based on file path, chunk index, and content — enabling safe re-ingestion without duplicates.

## Configuration

Edit `.env` to override any setting. All available options:

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `LLM_MODEL` | `google/flan-t5-base` | HuggingFace text generation model |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `CHROMA_COLLECTION` | `rag_documents` | ChromaDB collection name |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K` | `5` | Default number of chunks retrieved per query |
| `FILES_DIR` | `./files` | Default directory for file watching/indexing |
| `API_HOST` | `0.0.0.0` | API bind host |
| `API_PORT` | `8000` | API bind port |

## Upgrading the LLM

For better quality (needs more RAM), change `LLM_MODEL` in `.env`:
- `google/flan-t5-large` — better quality, ~1.5GB
- `google/flan-t5-xl` — best quality, ~6GB RAM

For GPU acceleration, install the CUDA version of torch:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```
