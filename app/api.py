"""
api.py
──────
FastAPI backend exposing two endpoints:

  POST /upload  → ingest one or more documents
  POST /query   → ask a question against ingested documents
  GET  /health  → health check
"""

import os
import shutil
import tempfile
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from app.ingestion import ingest_documents
from app.rag_graph  import run_query

load_dotenv()

app = FastAPI(
    title="RAG Document Q&A API",
    description="LangGraph-powered RAG pipeline — upload docs and ask questions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


# ── Request / Response schemas ─────────────────────────────────────
class QueryRequest(BaseModel):
    question: str

class SourceChunk(BaseModel):
    file:    str
    page:    str | int
    snippet: str

class QueryResponse(BaseModel):
    question:    str
    answer:      str
    sources:     List[SourceChunk]
    retry_count: int


# ── Endpoints ──────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "RAG Document Q&A"}


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """
    Upload one or more documents (PDF, DOCX, TXT).
    Ingests them into ChromaDB automatically.
    """
    tmp_paths = []
    try:
        for file in files:
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}"
                )
            # Save to temp file
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=ext, prefix=file.filename + "_"
            ) as tmp:
                shutil.copyfileobj(file.file, tmp)
                tmp_paths.append(tmp.name)

        result = ingest_documents(tmp_paths)
        return {
            "message": "Documents ingested successfully.",
            "details": result,
        }
    finally:
        # Clean up temp files
        for p in tmp_paths:
            if os.path.exists(p):
                os.remove(p)


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    """
    Ask a question. The LangGraph pipeline retrieves, grades,
    optionally rewrites the query, generates, and checks for hallucinations.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = run_query(request.question)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Run locally ────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)
