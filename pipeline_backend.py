"""End-to-end meeting transcript processing pipeline."""

from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from chunker_chunking import TranscriptChunker
from config_backend import settings
from models_backend import MeetingSummary, QueryResponse, Transcript
from service_embeddings import EmbeddingService
from service_rag import RAGService
from store_db import PostgresStore
from whisper_transcriber_transcription import WhisperTranscriber

console = Console()


class NoteFlowPipeline:
    """
    End-to-end NLP pipeline:
    Audio/Text → Whisper → Chunking → Embeddings → Vector Store → RAG/GPT-4
    """

    def __init__(self) -> None:
        settings.ensure_dirs()
        self.transcriber = WhisperTranscriber()
        self.chunker = TranscriptChunker()
        self.embeddings = EmbeddingService()
        self.store = PostgresStore()
        self.vector_store = self.store
        self.rag = RAGService(
            vector_store=self.vector_store,
            embedding_service=self.embeddings,
        )

    def ingest_audio(self, audio_path: Path, title: str | None = None) -> Transcript:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            progress.add_task("Transcribing with Whisper...", total=None)
            transcript = self.transcriber.transcribe(audio_path, title=title)
        return self._index_transcript(transcript)

    def ingest_text(self, text_path: Path, title: str | None = None) -> Transcript:
        transcript = self.transcriber.transcribe_text_file(text_path, title=title)
        return self._index_transcript(transcript)

    def ingest_transcript(self, transcript: Transcript) -> Transcript:
        return self._index_transcript(transcript)

    def _index_transcript(self, transcript: Transcript) -> Transcript:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("Saving transcript...", total=None)
            self.store.save_transcript(transcript)

            progress.update(task, description="Chunking transcript...")
            chunks = self.chunker.chunk_transcript(transcript)

            progress.update(task, description=f"Generating embeddings ({len(chunks)} chunks)...")
            embeddings = self.embeddings.embed_chunks(chunks)

            progress.update(task, description="Indexing in vector store...")
            self.vector_store.delete_transcript(transcript.id)
            self.vector_store.add_chunks(
                chunks,
                embeddings,
                extra_metadata={"title": transcript.title},
            )

        console.print(
            f"[green]✓[/green] Indexed [bold]{transcript.title}[/bold] "
            f"({len(chunks)} chunks, {self.vector_store.count()} total vectors)"
        )
        return transcript

    def summarize(self, transcript_id: str) -> MeetingSummary:
        transcript = self.store.load_transcript(transcript_id)
        summary = self.rag.summarize_transcript(transcript)
        self.store.save_summary(summary)
        return summary

    def ask(self, question: str, transcript_id: str | None = None, top_k: int = 5) -> QueryResponse:
        return self.rag.query(question, top_k=top_k, transcript_id=transcript_id)

    def batch_ingest_directory(self, directory: Path, pattern: str = "*_sample.txt") -> list[Transcript]:
        directory = Path(directory)
        files = sorted(directory.glob(pattern))
        console.print(f"[blue]Batch ingesting {len(files)} files from {directory}[/blue]")
        results: list[Transcript] = []
        for i, file_path in enumerate(files, 1):
            console.print(f"[dim]({i}/{len(files)})[/dim] {file_path.name}")
            results.append(self.ingest_text(file_path))
        return results

    def stats(self) -> dict:
        return {
            "stored_transcripts": len(self.store.list_transcripts()),
            "indexed_transcripts": len(self.vector_store.list_transcript_ids()),
            "vector_count": self.vector_store.count(),
            "whisper_model": settings.whisper_model,
            "embedding_model": settings.embedding_model,
            "gpt_model": settings.gpt_model,
            "database": "postgresql+pgvector",
        }
