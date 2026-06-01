from typing import List
from dataclasses import dataclass
from langchain.schema import Document
from loguru import logger
from app.core.config import get_settings
from app.core.vector_store import VectorStore

settings = get_settings()


@dataclass
class RetrievalResult:
    """Everything the graph needs after retrieval."""
    chunks: List[Document]
    context: str
    scores: List[float]
    top_score: float
    avg_score: float
    is_confident: bool
    source_pages: List[str]


class Retriever:

    def __init__(self):
        self.vector_store = VectorStore()
        self.top_k = settings.top_k_results
        self.threshold = settings.confidence_threshold

    def retrieve(self, query: str) -> RetrievalResult:
        """Main method — search and return results."""
        logger.info(f"Retrieving chunks for: '{query[:60]}'")

        # Step 1: Search ChromaDB
        raw_results = self.vector_store.search(query, k=self.top_k)

        # Step 2: If nothing found return empty result
        if not raw_results:
            logger.warning("No chunks found in ChromaDB!")
            return self._empty_result()

        # Step 3: Separate chunks and scores
        chunks = [doc for doc, score in raw_results]
        scores = [score for doc, score in raw_results]

        # Step 4: Calculate confidence
        top_score = max(scores)
        avg_score = sum(scores) / len(scores)
        is_confident = top_score >= self.threshold

        logger.info(
            f"top_score={top_score:.2f} | "
            f"avg={avg_score:.2f} | "
            f"confident={is_confident}"
        )

        # Step 5: Build context string for LLM
        context = self._build_context(chunks, scores)

        # Step 6: Get source file names
        sources = self._get_sources(chunks)

        return RetrievalResult(
            chunks=chunks,
            context=context,
            scores=scores,
            top_score=round(top_score, 4),
            avg_score=round(avg_score, 4),
            is_confident=is_confident,
            source_pages=sources,
        )

    def _build_context(self, chunks, scores) -> str:
        """Join all chunks into one text for the LLM."""
        parts = []
        for i, (chunk, score) in enumerate(zip(chunks, scores), start=1):
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", "?")
            parts.append(
                f"[Chunk {i} | {source} | page {page} | score {score:.2f}]\n"
                f"{chunk.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    def _get_sources(self, chunks) -> List[str]:
        """Get unique source file references."""
        seen = set()
        sources = []
        for chunk in chunks:
            src = chunk.metadata.get("source", "unknown")
            pg = chunk.metadata.get("page", "?")
            ref = f"{src} (page {pg})"
            if ref not in seen:
                seen.add(ref)
                sources.append(ref)
        return sources

    def _empty_result(self) -> RetrievalResult:
        return RetrievalResult(
            chunks=[],
            context="",
            scores=[],
            top_score=0.0,
            avg_score=0.0,
            is_confident=False,
            source_pages=[],
        )