import sys
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from app.api.routes import router
from app.core.config import get_settings

settings = get_settings()

# ── LOGGER SETUP ──────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="DEBUG",
    colorize=True,
)

# Create logs folder
Path("logs").mkdir(exist_ok=True)
logger.add("logs/app.log", rotation="10 MB", level="INFO")

# ── CREATE APP ────────────────────────────────────────────
app = FastAPI(
    title="RAG Customer Support Assistant",
    description=(
        "AI-powered customer support using:\n"
        "- RAG (Retrieval Augmented Generation)\n"
        "- LangGraph workflow\n"
        "- ChromaDB vector store\n"
        "- HITL escalation\n\n"
        "Upload PDFs at POST /api/v1/ingest\n"
        "Ask questions at POST /api/v1/query"
    ),
    version="1.0.0",
    docs_url="/docs",
)

# ── CORS ──────────────────────────────────────────────────
# Allows frontend apps to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── ROUTES ────────────────────────────────────────────────
app.include_router(router, prefix="/api/v1", tags=["RAG Support"])


# ── ROOT ──────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "message": "RAG Customer Support Assistant is running!",
        "docs": "http://localhost:8000/docs",
        "health": "http://localhost:8000/api/v1/health",
    }


# ── STARTUP MESSAGE ───────────────────────────────────────
@app.on_event("startup")
async def startup():
    logger.info("=" * 45)
    logger.info("  RAG Customer Support Assistant")
    logger.info(f"  LLM     : {settings.llm_model}")
    logger.info(f"  Embeddings : {settings.embedding_provider}")
    logger.info(f"  HITL Mode  : {settings.hitl_mode}")
    logger.info("  Docs at : http://localhost:8000/docs")
    logger.info("=" * 45)


# ── RUN DIRECTLY ──────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )