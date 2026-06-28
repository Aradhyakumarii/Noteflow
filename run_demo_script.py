"""Demo script: batch ingest sample transcripts and run RAG queries."""

from pathlib import Path

from dotenv import load_dotenv
from rich import print as rprint
from rich.panel import Panel

from pipeline_backend import NoteFlowPipeline

load_dotenv()


def main() -> None:
    samples_dir = Path(__file__).parent
    pipeline = NoteFlowPipeline()

    rprint("[bold blue]NoteFlow_edge_pro — Demo[/bold blue]\n")

    rprint("[cyan]Step 1:[/cyan] Batch ingesting sample transcripts...")
    transcripts = pipeline.batch_ingest_directory(samples_dir, pattern="*_sample.txt")

    rprint(f"\n[cyan]Step 2:[/cyan] Pipeline stats")
    for key, value in pipeline.stats().items():
        rprint(f"  {key}: {value}")

    if not transcripts:
        rprint("[yellow]No transcripts found. Add *_sample.txt files to the project root[/yellow]")
        return

    first_id = transcripts[0].id
    rprint(f"\n[cyan]Step 3:[/cyan] Generating GPT-4 summary for [bold]{first_id}[/bold]...")
    summary = pipeline.summarize(first_id)
    rprint(Panel(summary.executive_summary, title="Executive Summary", border_style="green"))
    rprint("Action items:", summary.action_items)

    rprint("\n[cyan]Step 4:[/cyan] RAG query across all indexed meetings...")
    response = pipeline.ask("What action items were assigned to Priya?")
    rprint(Panel(response.answer, title="RAG Answer", border_style="green"))


if __name__ == "__main__":
    main()
