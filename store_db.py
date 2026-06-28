"""PostgreSQL + pgvector persistence for transcripts, summaries, and RAG chunks."""

from __future__ import annotations

import json
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from config_backend import settings
from models_backend import Chunk, MeetingSummary, RetrievalResult, Transcript, TranscriptSegment
from schema_db import INIT_SQL


class PostgresStore:
    """Unified store replacing JSON files and ChromaDB."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or settings.database_url
        self.embedding_dimensions = settings.embedding_dimensions
        self._conn = psycopg.connect(self.database_url, row_factory=dict_row)
        register_vector(self._conn)
        self.init_schema()

    def close(self) -> None:
        self._conn.close()

    def init_schema(self) -> None:
        sql = INIT_SQL.format(embedding_dimensions=self.embedding_dimensions)
        with self._conn.cursor() as cur:
            cur.execute(sql)
        self._conn.commit()

    def save_transcript(self, transcript: Transcript) -> None:
        segments = [segment.model_dump() for segment in transcript.segments]
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO transcripts (
                    id, title, source_file, created_at, duration_seconds,
                    full_text, segments, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    title = EXCLUDED.title,
                    source_file = EXCLUDED.source_file,
                    created_at = EXCLUDED.created_at,
                    duration_seconds = EXCLUDED.duration_seconds,
                    full_text = EXCLUDED.full_text,
                    segments = EXCLUDED.segments,
                    metadata = EXCLUDED.metadata
                """,
                (
                    transcript.id,
                    transcript.title,
                    transcript.source_file,
                    transcript.created_at,
                    transcript.duration_seconds,
                    transcript.full_text,
                    json.dumps(segments),
                    json.dumps(transcript.metadata),
                ),
            )
        self._conn.commit()

    def load_transcript(self, transcript_id: str) -> Transcript:
        with self._conn.cursor() as cur:
            cur.execute("SELECT * FROM transcripts WHERE id = %s", (transcript_id,))
            row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"Transcript not found: {transcript_id}")

        segments_raw = row["segments"] or []
        if isinstance(segments_raw, str):
            segments_raw = json.loads(segments_raw)
        metadata = row["metadata"] or {}
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        return Transcript(
            id=row["id"],
            title=row["title"],
            source_file=row["source_file"] or "",
            created_at=row["created_at"],
            duration_seconds=row["duration_seconds"],
            full_text=row["full_text"],
            segments=[TranscriptSegment.model_validate(s) for s in segments_raw],
            metadata=metadata,
        )

    def list_transcripts(self) -> list[str]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT id FROM transcripts ORDER BY created_at DESC")
            rows = cur.fetchall()
        return [row["id"] for row in rows]

    def save_summary(self, summary: MeetingSummary) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO meeting_summaries (
                    transcript_id, title, executive_summary, key_decisions,
                    action_items, participants, topics, follow_ups
                ) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb)
                ON CONFLICT (transcript_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    executive_summary = EXCLUDED.executive_summary,
                    key_decisions = EXCLUDED.key_decisions,
                    action_items = EXCLUDED.action_items,
                    participants = EXCLUDED.participants,
                    topics = EXCLUDED.topics,
                    follow_ups = EXCLUDED.follow_ups,
                    created_at = NOW()
                """,
                (
                    summary.transcript_id,
                    summary.title,
                    summary.executive_summary,
                    json.dumps(summary.key_decisions),
                    json.dumps(summary.action_items),
                    json.dumps(summary.participants),
                    json.dumps(summary.topics),
                    json.dumps(summary.follow_ups),
                ),
            )
        self._conn.commit()

    def load_summary(self, transcript_id: str) -> MeetingSummary:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM meeting_summaries WHERE transcript_id = %s",
                (transcript_id,),
            )
            row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"Summary not found: {transcript_id}")

        return MeetingSummary(
            transcript_id=row["transcript_id"],
            title=row["title"],
            executive_summary=row["executive_summary"],
            key_decisions=_json_list(row["key_decisions"]),
            action_items=_json_list(row["action_items"]),
            participants=_json_list(row["participants"]),
            topics=_json_list(row["topics"]),
            follow_ups=_json_list(row["follow_ups"]),
        )

    def has_summary(self, transcript_id: str) -> bool:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM meeting_summaries WHERE transcript_id = %s",
                (transcript_id,),
            )
            return cur.fetchone() is not None

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        extra_metadata: dict | None = None,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")

        with self._conn.cursor() as cur:
            for chunk, embedding in zip(chunks, embeddings):
                metadata = {**chunk.metadata, **(extra_metadata or {})}
                cur.execute(
                    """
                    INSERT INTO transcript_chunks (
                        id, transcript_id, chunk_index, text, token_count, metadata, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        transcript_id = EXCLUDED.transcript_id,
                        chunk_index = EXCLUDED.chunk_index,
                        text = EXCLUDED.text,
                        token_count = EXCLUDED.token_count,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        chunk.id,
                        chunk.transcript_id,
                        chunk.index,
                        chunk.text,
                        chunk.token_count,
                        json.dumps(metadata),
                        embedding,
                    ),
                )
        self._conn.commit()
        return len(chunks)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        transcript_id: str | None = None,
    ) -> list[RetrievalResult]:
        with self._conn.cursor() as cur:
            if transcript_id:
                cur.execute(
                    """
                    SELECT
                        id,
                        transcript_id,
                        text,
                        metadata,
                        1 - (embedding <=> %s::vector) AS score
                    FROM transcript_chunks
                    WHERE transcript_id = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, transcript_id, query_embedding, top_k),
                )
            else:
                cur.execute(
                    """
                    SELECT
                        id,
                        transcript_id,
                        text,
                        metadata,
                        1 - (embedding <=> %s::vector) AS score
                    FROM transcript_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, query_embedding, top_k),
                )
            rows = cur.fetchall()

        results: list[RetrievalResult] = []
        for row in rows:
            metadata = row["metadata"] or {}
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            results.append(
                RetrievalResult(
                    chunk_id=row["id"],
                    transcript_id=row["transcript_id"],
                    text=row["text"],
                    score=round(float(row["score"]), 4),
                    metadata=metadata,
                )
            )
        return results

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS count FROM transcript_chunks")
            row = cur.fetchone()
        return int(row["count"]) if row else 0

    def delete_transcript(self, transcript_id: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM transcript_chunks WHERE transcript_id = %s",
                (transcript_id,),
            )
        self._conn.commit()

    def list_transcript_ids(self) -> list[str]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT transcript_id
                FROM transcript_chunks
                ORDER BY transcript_id
                """
            )
            rows = cur.fetchall()
        return [row["transcript_id"] for row in rows]


def _json_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = json.loads(value)
    return list(value)
