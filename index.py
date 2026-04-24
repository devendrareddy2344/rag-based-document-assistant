"""
index.py — Standalone indexing script.

Run this once (or after adding new documents) to build the vector index.

Usage:
    python index.py
    python index.py --data-dir ./data --force
"""

from __future__ import annotations

import argparse
import sys
import time

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

from src.config import DATA_DIR
from src.pipeline import RAGPipeline

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index documents into the RAG vector store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python index.py                        # index ./data (skip if already done)
  python index.py --force                # clear and re-index
  python index.py --data-dir /my/docs    # custom directory
        """,
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help=f"Directory containing documents to index (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Clear the existing index and re-index all documents.",
    )
    args = parser.parse_args()

    console.rule("[bold cyan]RAG Document Q&A Bot — Indexing Step")

    try:
        start = time.perf_counter()
        pipeline = RAGPipeline()
        stats = pipeline.index(data_dir=args.data_dir, force=args.force)
        elapsed = time.perf_counter() - start

        # Summary table
        table = Table(title="Indexing Summary", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Documents Processed", str(stats["files_found"]))
        table.add_row("Chunks Created", str(stats["chunks_created"]))
        table.add_row("Chunks in Vector Store", str(stats["chunks_stored"]))
        table.add_row("Time Elapsed", f"{elapsed:.1f}s")

        console.print(table)
        console.print(
            Panel(
                "[bold green]✔  Indexing complete![/]\n"
                "Run [cyan]python main.py[/] to start the Q&A bot.",
                border_style="green",
            )
        )

    except FileNotFoundError as e:
        console.print(f"[bold red]Error:[/] {e}")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected error:[/] {e}")
        raise


if __name__ == "__main__":
    main()
