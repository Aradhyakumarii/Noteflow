"""Migrate legacy JSON transcript files into PostgreSQL."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich import print as rprint

from chunker_chunking import TranscriptChunker
from config_backend import settings
from models_backend import MeetingSummary, Transcript
from service_embeddings import EmbeddingService
from store_db import PostgresStore


def import_json_transcripts(store: PostgresStore, transcripts_path: Path) -> int:
    count = 0
    for path in sorted(transcripts_path.glob("*.json")):
        if path.stem.endswith("_summary"):
            continue
        transcript = Transcript.model_validate_json(path.read_text(encoding="utf-8"))
        store.save_transcript(transcript)
        count += 1
        rprint(f"[green]Imported transcript[/green] {transcript.id}")

        summary_path = transcripts_path / f"{transcript.id}_summary.json"
        if summary_path.exists():
            summary = MeetingSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
            store.save_summary(summary)
            rprint(f"[green]Imported summary[/green] {transcript.id}")
    return count


def reindex_transcripts(store: PostgresStore) -> int:
    chunker = TranscriptChunker()
    embeddings = EmbeddingService()
    indexed = 0

    for transcript_id in store.list_transcripts():
        transcript = store.load_transcript(transcript_id)
        store.delete_transcript(transcript_id)
        chunks = chunker.chunk_transcript(transcript)
        vectors = embeddings.embed_chunks(chunks)
        store.add_chunks(chunks, vectors, extra_metadata={"title": transcript.title})
        indexed += 1
        rprint(
            f"[blue]Reindexed[/blue] {transcript.title} "
            f"({len(chunks)} chunks)"
        )
    return indexed


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate legacy JSON data to PostgreSQL")
    parser.add_argument(
        "--transcripts-path",
        type=Path,
        default=settings.transcripts_path,
        help="Directory containing legacy *.json transcript files",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Re-chunk and re-embed all transcripts (requires OPENAI_API_KEY)",
    )
    args = parser.parse_args()

    store = PostgresStore()
    imported = import_json_transcripts(store, args.transcripts_path)
    rprint(f"\n[bold]Imported {imported} transcript(s)[/bold]")

    if args.reindex:
        reindexed = reindex_transcripts(store)
        rprint(f"[bold]Reindexed {reindexed} transcript(s)[/bold]")
    else:
        rprint(
            "[dim]Tip: run with --reindex to rebuild pgvector embeddings "
            "(requires OPENAI_API_KEY)[/dim]"
        )


if __name__ == "__main__":
    main()
