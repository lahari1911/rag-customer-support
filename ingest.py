import sys
import argparse
from pathlib import Path
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent))

from app.core.config import get_settings
from app.core.document_processor import DocumentProcessor
from app.core.vector_store import VectorStore

settings = get_settings()
console = Console()


def ingest(pdf_path: str = None, clear_first: bool = False):
    """Main ingestion function."""

    processor = DocumentProcessor()
    vector_store = VectorStore()

    # Clear existing data if requested
    if clear_first:
        console.print(Panel("[yellow]Clearing existing data...[/yellow]"))
        vector_store.clear()

    # Load PDFs
    if pdf_path:
        console.print(f"\n[cyan]Loading PDF: {pdf_path}[/cyan]")
        chunks = processor.load_single_pdf(pdf_path)
    else:
        pdf_dir = settings.pdf_dir
        console.print(f"\n[cyan]Loading all PDFs from: {pdf_dir}[/cyan]")
        chunks = processor.load_directory(pdf_dir)

    # Check if we got any chunks
    if not chunks:
        console.print(Panel(
            "[red]No documents found!\n"
            f"Add PDF files to: {settings.pdf_dir}[/red]"
        ))
        return

    # Show chunk statistics
    stats = processor.get_stats(chunks)
    show_stats(stats)

    # Store in ChromaDB
    console.print("\n[cyan]Storing in ChromaDB...[/cyan]")
    vector_store.ingest_documents(chunks)

    # Show success
    console.print(Panel(
        f"[green]Ingestion Complete!\n\n"
        f"Chunks stored : {stats['total_chunks']}\n"
        f"Avg length    : {stats['avg_chunk_length']} chars\n"
        f"Sources       : {', '.join(stats['source_files'])}\n\n"
        f"Now run: uvicorn main:app --reload[/green]",
        title="Success!",
        border_style="green",
    ))


def show_stats(stats: dict):
    """Show a nice stats table."""
    table = Table(title="Document Stats", border_style="cyan")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Total Chunks", str(stats.get("total_chunks", 0)))
    table.add_row("Avg Length", f"{stats.get('avg_chunk_length', 0)} chars")
    table.add_row("Min Length", f"{stats.get('min_chunk_length', 0)} chars")
    table.add_row("Max Length", f"{stats.get('max_chunk_length', 0)} chars")
    table.add_row("Source Files", str(stats.get("source_files", [])))

    console.print(table)


def show_collection_stats():
    """Show what is currently in ChromaDB."""
    vector_store = VectorStore()
    stats = vector_store.get_stats()

    table = Table(title="ChromaDB Stats", border_style="blue")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")

    for k, v in stats.items():
        table.add_row(k, str(v))

    console.print(table)


# ── CLI ───────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG - Knowledge Base Ingestion Tool"
    )
    parser.add_argument(
        "--pdf", type=str, default=None,
        help="Path to specific PDF file"
    )
    parser.add_argument(
        "--clear", action="store_true",
        help="Clear existing data before ingesting"
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Show current ChromaDB stats"
    )

    args = parser.parse_args()

    console.print(Panel(
        "[blue]RAG Customer Support\nKnowledge Base Ingestion Tool[/blue]",
        border_style="blue",
    ))

    if args.stats:
        show_collection_stats()
    else:
        ingest(pdf_path=args.pdf, clear_first=args.clear)