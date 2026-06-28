"""FastAPI REST API for NoteFlow_edge_pro."""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from models_backend import MeetingSummary, QueryResponse, Transcript
from pipeline_backend import NoteFlowPipeline
from version_backend import __version__

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

app = FastAPI(
    title="NoteFlow_edge_pro",
    description="End-to-end NLP pipeline for meeting transcripts — Whisper, RAG, GPT-4",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline: NoteFlowPipeline | None = None


def get_pipeline() -> NoteFlowPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = NoteFlowPipeline()
    return _pipeline


class IngestTextRequest(BaseModel):
    id: str
    title: str
    text: str


class QueryRequest(BaseModel):
    question: str
    transcript_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health():
    try:
        get_pipeline().store.count()
        db_status = "connected"
    except Exception as exc:
        db_status = f"error: {exc}"
    return {"status": "ok", "version": __version__, "database": db_status}


@app.get("/stats")
def stats():
    return get_pipeline().stats()


@app.post("/ingest/text")
def ingest_text(body: IngestTextRequest):
    pipeline = get_pipeline()
    transcript = Transcript(
        id=body.id,
        title=body.title,
        source_file="api",
        full_text=body.text,
        metadata={"source": "api"},
    )
    pipeline.ingest_transcript(transcript)
    return {"status": "indexed", "transcript_id": body.id, "title": body.title}


@app.post("/ingest/audio")
async def ingest_audio(
    file: UploadFile = File(...),
    title: str | None = None,
):
    pipeline = get_pipeline()
    upload_dir = Path(__file__).resolve().parent.parent / "data" / "audio"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / file.filename
    content = await file.read()
    dest.write_bytes(content)

    transcript = pipeline.ingest_audio(dest, title=title)
    return {
        "status": "indexed",
        "transcript_id": transcript.id,
        "title": transcript.title,
        "duration_seconds": transcript.duration_seconds,
    }


@app.post("/summarize/{transcript_id}", response_model=MeetingSummary)
def summarize(transcript_id: str):
    pipeline = get_pipeline()
    try:
        return pipeline.summarize(transcript_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest):
    pipeline = get_pipeline()
    return pipeline.ask(body.question, transcript_id=body.transcript_id, top_k=body.top_k)


class TranscriptListItem(BaseModel):
    id: str
    title: str
    created_at: str | None = None
    duration_seconds: float | None = None
    has_summary: bool = False
    word_count: int = 0


@app.get("/transcripts")
def list_transcripts():
    pipeline = get_pipeline()
    items: list[TranscriptListItem] = []
    for transcript_id in pipeline.store.list_transcripts():
        try:
            transcript = pipeline.store.load_transcript(transcript_id)
            items.append(
                TranscriptListItem(
                    id=transcript.id,
                    title=transcript.title,
                    created_at=transcript.created_at.isoformat() if transcript.created_at else None,
                    duration_seconds=transcript.duration_seconds,
                    has_summary=pipeline.store.has_summary(transcript_id),
                    word_count=len(transcript.full_text.split()),
                )
            )
        except Exception:
            items.append(TranscriptListItem(id=transcript_id, title=transcript_id))
    return {"transcripts": items}


@app.get("/transcripts/{transcript_id}", response_model=Transcript)
def get_transcript(transcript_id: str):
    pipeline = get_pipeline()
    try:
        return pipeline.store.load_transcript(transcript_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/transcripts/{transcript_id}/summary", response_model=MeetingSummary)
def get_summary(transcript_id: str):
    pipeline = get_pipeline()
    try:
        return pipeline.store.load_summary(transcript_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


if (FRONTEND_DIST / "index.html").exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:

    @app.get("/")
    def serve_ui():
        return {
            "message": "NoteFlow_edge_pro API is running. Build the UI with: cd frontend && npm install && npm run build",
            "docs": "/docs",
        }
