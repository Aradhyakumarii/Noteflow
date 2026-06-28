from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    id: str
    title: str
    source_file: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    duration_seconds: float | None = None
    full_text: str
    segments: list[TranscriptSegment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    id: str
    transcript_id: str
    index: int
    text: str
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    chunk_id: str
    transcript_id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class MeetingSummary(BaseModel):
    transcript_id: str
    title: str
    executive_summary: str
    key_decisions: list[str]
    action_items: list[str]
    participants: list[str]
    topics: list[str]
    follow_ups: list[str]


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievalResult]
    model: str
