"""NoteFlow_edge_pro CLI."""

from pathlib import Path

import typer
from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from pipeline_backend import NoteFlowPipeline

app = typer.Typer(
    name="noteflow",
    help="NoteFlow_edge_pro — Meeting transcript NLP pipeline",
    add_completion=False,
)


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="Audio (.mp3/.wav) or text (.txt) file"),
    title: str | None = typer.Option(None, "--title", "-t", help="Meeting title"),
) -> None:
    """Ingest and index a meeting recording or transcript."""
    pipeline = NoteFlowPipeline()
    suffix = path.suffix.lower()
    if suffix in {".mp3", ".wav", ".m4a", ".flac", ".ogg"}:
        pipeline.ingest_audio(path, title=title)
    elif suffix == ".txt":
        pipeline.ingest_text(path, title=title)
    else:
        rprint(f"[red]Unsupported file type:[/red] {suffix}")
        raise typer.Exit(1)


@app.command()
def batch(
    directory: Path = typer.Argument(..., help="Directory of sample .txt transcripts"),
    pattern: str = typer.Option("*_sample.txt", "--pattern", "-p"),
) -> None:
    """Batch ingest all transcripts in a directory."""
    pipeline = NoteFlowPipeline()
    pipeline.batch_ingest_directory(directory, pattern=pattern)


@app.command()
def summarize(
    transcript_id: str = typer.Argument(..., help="Transcript ID to summarize"),
) -> None:
    """Generate GPT-4 structured summary for a transcript."""
    pipeline = NoteFlowPipeline()
    summary = pipeline.summarize(transcript_id)

    table = Table(title=f"Summary: {summary.title}")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Executive Summary", summary.executive_summary)
    table.add_row("Key Decisions", "\n".join(f"• {d}" for d in summary.key_decisions) or "—")
    table.add_row("Action Items", "\n".join(f"• {a}" for a in summary.action_items) or "—")
    table.add_row("Participants", ", ".join(summary.participants) or "—")
    table.add_row("Topics", ", ".join(summary.topics) or "—")
    rprint(table)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question about meeting(s)"),
    transcript_id: str | None = typer.Option(None, "--id", "-i", help="Limit to one transcript"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
) -> None:
    """Ask a question using RAG over indexed transcripts."""
    pipeline = NoteFlowPipeline()
    response = pipeline.ask(question, transcript_id=transcript_id, top_k=top_k)

    rprint(Panel(response.answer, title=f"Answer ({response.model})", border_style="green"))
    if response.sources:
        rprint("\n[dim]Sources:[/dim]")
        for src in response.sources:
            rprint(f"  • [{src.transcript_id}] score={src.score}: {src.text[:120]}...")


@app.command()
def stats() -> None:
    """Show pipeline statistics."""
    pipeline = NoteFlowPipeline()
    data = pipeline.stats()
    table = Table(title="NoteFlow_edge_pro Pipeline Stats")
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    for key, value in data.items():
        table.add_row(key.replace("_", " ").title(), str(value))
    rprint(table)


@app.command()
def db_init() -> None:
    """Initialize PostgreSQL schema (pgvector extension + tables)."""
    from store_db import PostgresStore

    store = PostgresStore()
    store.close()
    rprint("[green]Database schema initialized successfully.[/green]")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Start the FastAPI server."""
    import uvicorn

    uvicorn.run("api_backend:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
