from pathlib import Path
from typing import List
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from loguru import logger
from app.core.config import get_settings

settings = get_settings()


class DocumentProcessor:

    def __init__(self):
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap

        # This splitter tries to split on paragraphs first,
        # then sentences, then words — keeps meaning intact
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def load_single_pdf(self, pdf_path: str) -> List[Document]:
        """Load one PDF file and return chunks."""
        path = Path(pdf_path)

        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Loading PDF: {path.name}")

        # Step 1: Load PDF pages
        loader = PyPDFLoader(str(path))
        pages = loader.load()
        logger.info(f"Total pages loaded: {len(pages)}")

        # Step 2: Clean each page
        cleaned_pages = []
        for page in pages:
            # Remove extra spaces and newlines
            clean_text = " ".join(page.page_content.split())
            page.page_content = clean_text
            page.metadata["source"] = path.name
            page.metadata["page"] = page.metadata.get("page", 0) + 1
            cleaned_pages.append(page)

        # Step 3: Split into chunks
        chunks = self.splitter.split_documents(cleaned_pages)
        logger.info(f"Total chunks created: {len(chunks)}")

        return chunks

    def load_directory(self, pdf_dir: str = None) -> List[Document]:
        """Load all PDFs from a folder."""
        if pdf_dir is None:
            pdf_dir = settings.pdf_dir

        dir_path = Path(pdf_dir)

        if not dir_path.exists():
            raise FileNotFoundError(f"Folder not found: {pdf_dir}")

        # Find all PDF files
        pdf_files = list(dir_path.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDFs found in: {pdf_dir}")
            return []

        logger.info(f"Found {len(pdf_files)} PDF files")

        # Load each PDF one by one
        all_chunks = []
        for pdf_file in pdf_files:
            chunks = self.load_single_pdf(str(pdf_file))
            all_chunks.extend(chunks)

        logger.success(f"Total chunks ready: {len(all_chunks)}")
        return all_chunks

    def get_stats(self, chunks: List[Document]) -> dict:
        """Show basic info about the chunks."""
        if not chunks:
            return {"total_chunks": 0}

        lengths = [len(c.page_content) for c in chunks]
        sources = set(c.metadata.get("source", "unknown") for c in chunks)

        return {
            "total_chunks": len(chunks),
            "avg_chunk_length": round(sum(lengths) / len(lengths)),
            "min_chunk_length": min(lengths),
            "max_chunk_length": max(lengths),
            "source_files": list(sources),
        }