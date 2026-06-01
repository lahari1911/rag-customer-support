from pathlib import Path
from typing import List
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from loguru import logger
from app.core.config import get_settings
from app.core.embeddings import get_embedding_model

settings = get_settings()


class VectorStore:

    def __init__(self):
        self.embedding_fn = get_embedding_model()
        self.persist_dir = settings.chroma_persist_dir
        self.collection_name = settings.chroma_collection_name
        self._store = None

        # Create chroma_db folder if not exists
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

    def ingest_documents(self, chunks: List[Document]) -> None:
        """Save chunks into ChromaDB."""
        if not chunks:
            logger.warning("No chunks to save!")
            return

        logger.info(f"Saving {len(chunks)} chunks to ChromaDB...")

        self._store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_fn,
            collection_name=self.collection_name,
            persist_directory=self.persist_dir,
        )

        logger.success("Chunks saved successfully in ChromaDB!")

    def search(self, query: str, k: int = None) -> List:
        """Search ChromaDB for relevant chunks."""
        if k is None:
            k = settings.top_k_results

        store = self._load_store()

        logger.info(f"Searching for: '{query[:50]}'")

        results = store.similarity_search_with_relevance_scores(query, k=k)

        logger.info(f"Found {len(results)} relevant chunks")

        return results

    def get_stats(self) -> dict:
        """Show how many documents are stored."""
        try:
            import chromadb
            client = chromadb.PersistentClient(path=self.persist_dir)
            collection = client.get_collection(self.collection_name)
            count = collection.count()
            return {
                "collection_name": self.collection_name,
                "total_documents": count,
                "persist_dir": self.persist_dir,
                "status": "ready" if count > 0 else "empty",
            }
        except Exception as e:
            return {
                "collection_name": self.collection_name,
                "status": "not created yet",
                "error": str(e),
            }

    def clear(self) -> None:
        """Delete all documents from ChromaDB."""
        try:
            import chromadb
            client = chromadb.PersistentClient(path=self.persist_dir)
            client.delete_collection(self.collection_name)
            self._store = None
            logger.warning("ChromaDB collection cleared!")
        except Exception as e:
            logger.error(f"Could not clear: {e}")

    def _load_store(self) -> Chroma:
        """Load existing ChromaDB collection."""
        if self._store is None:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_fn,
                persist_directory=self.persist_dir,
            )
        return self._store