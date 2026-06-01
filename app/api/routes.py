import os
import shutil
import tempfile
from typing import Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, status
from pydantic import BaseModel, Field
from loguru import logger
from app.graph.workflow import run_query
from app.core.document_processor import DocumentProcessor
from app.core.vector_store import VectorStore

router = APIRouter()

# Shared instances
_vector_store = VectorStore()
_doc_processor = DocumentProcessor()


# ── REQUEST & RESPONSE MODELS ─────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        example="What is your refund policy?",
    )
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    intent: Optional[str] = None
    confidence_score: Optional[float] = None
    source_pages: Optional[list] = None
    escalated: Optional[bool] = None
    escalation_reason: Optional[str] = None
    session_id: Optional[str] = None


class IngestResponse(BaseModel):
    message: str
    filename: str
    chunks_created: int


# ── ENDPOINTS ─────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Main endpoint — send a question, get an answer.

    Flow inside:
    1. Intent classification
    2. ChromaDB search
    3. Escalation check
    4. LLM answer OR human escalation
    5. Return final answer
    """
    logger.info(f"POST /query → '{request.query[:50]}'")

    try:
        state = run_query(request.query)

        return QueryResponse(
            answer=state.get("final_answer", "No answer generated."),
            intent=state.get("intent"),
            confidence_score=state.get("confidence_score"),
            source_pages=state.get("source_pages"),
            escalated=state.get("escalated", False),
            escalation_reason=state.get("escalation_reason"),
            session_id=request.session_id,
        )

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {str(e)}",
        )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF and store it in ChromaDB.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted.",
        )

    logger.info(f"POST /ingest → {file.filename}")
    tmp_path = None

    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".pdf"
        ) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        # Process and ingest
        chunks = _doc_processor.load_single_pdf(tmp_path)

        # Tag with original filename
        for chunk in chunks:
            chunk.metadata["source"] = file.filename

        _vector_store.ingest_documents(chunks)

        return IngestResponse(
            message="PDF ingested successfully!",
            filename=file.filename,
            chunks_created=len(chunks),
        )

    except Exception as e:
        logger.error(f"Ingest failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Ingest failed: {str(e)}",
        )

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.get("/health")
async def health_check():
    """Check if everything is running fine."""
    from app.core.config import get_settings
    settings = get_settings()
    stats = _vector_store.get_stats()
    return {
        "status": "healthy",
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "knowledge_base": stats,
    }


@router.get("/stats")
async def get_stats():
    """Show ChromaDB collection statistics."""
    stats = _vector_store.get_stats()
    return stats


@router.delete("/collection")
async def clear_collection():
    """Clear all documents from ChromaDB."""
    try:
        _vector_store.clear()
        return {"message": "Knowledge base cleared!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))