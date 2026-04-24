"""
main.py — Interactive CLI Q&A bot.

Run after indexing documents with: python index.py

Usage:
    python main.py
    python main.py --top-k 8
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.rule import Rule
from rich import box

from src.config import TOP_K
from src.pipeline import RAGPipeline

console = Console()

BANNER = """
[bold cyan]
╔══════════════════════════════════════════════════════╗
║         RAG Document Q&A Bot  •  CLI Mode            ║
║   Powered by HuggingFace Embeddings + OpenRouter     ║
╚══════════════════════════════════════════════════════╝
[/bold cyan]
"""

HELP_TEXT = (
    "[dim]Commands: type your question to ask, "
    "[bold]stats[/bold] for index info, "
    "[bold]quit[/bold] / [bold]exit[/bold] to stop.[/dim]"
)


def _print_results(result: dict, question: str) -> None:
    """Pretty-print the Q&A result to the console."""

    console.print(Rule(f"[bold yellow]Answer", style="yellow"))
    console.print(Markdown(result["answer"]))

    # Sources table
    if result.get("sources"):
        table = Table(
            title="📄 Retrieved Sources",
            box=box.ROUNDED,
            header_style="bold blue",
            show_lines=True,
        )
        table.add_column("#", style="dim", width=3)
        table.add_column("File", style="cyan")
        table.add_column("Page/Section", style="magenta")
        table.add_column("Relevance", style="green")

        for i, src in enumerate(result["sources"], 1):
            table.add_row(
                str(i),
                src["file"],
                str(src["page"]),
                f"{src['score']:.1%}",
            )
        console.print(table)

    # Expanded context (optional, controlled by verbosity)
    if result.get("retrieved_chunks"):
        console.print(
            f"\n[dim]  Chunks used: {len(result['retrieved_chunks'])}  |  "
            f"Model: {result.get('model', 'unknown')}[/dim]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive RAG Q&A bot (CLI).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help=f"Number of chunks to retrieve per query (default: {TOP_K})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show full retrieved chunk text in output.",
    )
    args = parser.parse_args()

    console.print(BANNER)
    console.print(HELP_TEXT)

    # Load the pipeline (connects to persisted ChromaDB)
    try:
        pipeline = RAGPipeline(top_k=args.top_k)
    except Exception as e:
        console.print(f"[bold red]Failed to initialise pipeline:[/] {e}")
        sys.exit(1)

    # Check if index exists
    if pipeline._store.is_empty():
        console.print(
            Panel(
                "[bold red]⚠  The vector store is empty![/]\n\n"
                "Please run the indexing step first:\n"
                "  [bold cyan]python index.py[/]",
                border_style="red",
                title="Index Not Found",
            )
        )
        sys.exit(1)

    pstats = pipeline.stats()
    console.print(
        f"[green]✔  Index loaded:[/] {pstats['indexed_chunks']} chunks  |  "
        f"Model: [cyan]{pstats['embedding_model']}[/]\n"
    )

    # ─── Interactive loop ──────────────────────────────────────
    while True:
        try:
            question = console.input("[bold green]You:[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[bold]Goodbye![/]")
            break

        if not question:
            continue

        if question.lower() in {"quit", "exit", "q"}:
            console.print("[bold]Goodbye![/]")
            break

        if question.lower() == "stats":
            stats = pipeline.stats()
            for k, v in stats.items():
                console.print(f"  [cyan]{k}:[/] {v}")
            continue

        # Query the pipeline
        console.print()
        with console.status("[bold cyan]Searching and generating answer...[/]"):
            try:
                result = pipeline.query(question, top_k=args.top_k)
            except RuntimeError as e:
                console.print(f"[bold red]Error:[/] {e}")
                continue
            except Exception as e:
                console.print(f"[bold red]Unexpected error:[/] {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
                continue

        _print_results(result, question)

        if args.verbose and result.get("retrieved_chunks"):
            console.print(Rule("[dim]Retrieved Chunks (verbose)", style="dim"))
            for i, chunk in enumerate(result["retrieved_chunks"], 1):
                console.print(
                    Panel(
                        chunk["text"],
                        title=f"[dim]Chunk {i} | {chunk['source']} | "
                              f"p.{chunk['page']} | score {chunk['score']:.1%}[/dim]",
                        border_style="dim",
                    )
                )

        console.print()


if __name__ == "__main__":
    main()
