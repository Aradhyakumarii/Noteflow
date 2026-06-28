"""Text chunking for embedding and retrieval."""

import re

import tiktoken

from config_backend import settings
from models_backend import Chunk, Transcript


class TranscriptChunker:
    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        encoding_name: str = "cl100k_base",
    ) -> None:
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def chunk_transcript(self, transcript: Transcript) -> list[Chunk]:
        paragraphs = self._split_paragraphs(transcript.full_text)
        chunks: list[Chunk] = []
        buffer: list[str] = []
        buffer_tokens = 0
        chunk_index = 0

        for paragraph in paragraphs:
            para_tokens = self.count_tokens(paragraph)

            if para_tokens > self.chunk_size:
                if buffer:
                    chunks.append(self._make_chunk(transcript.id, chunk_index, buffer))
                    chunk_index += 1
                    buffer, buffer_tokens = [], 0
                new_chunks = self._split_oversized(transcript.id, paragraph, chunk_index)
                chunks.extend(new_chunks)
                chunk_index += len(new_chunks)
                continue

            if buffer_tokens + para_tokens > self.chunk_size and buffer:
                chunks.append(self._make_chunk(transcript.id, chunk_index, buffer))
                chunk_index += 1
                overlap_text = self._tail_overlap(buffer)
                buffer = [overlap_text, paragraph] if overlap_text else [paragraph]
                buffer_tokens = self.count_tokens("\n\n".join(buffer))
            else:
                buffer.append(paragraph)
                buffer_tokens += para_tokens

        if buffer:
            chunks.append(self._make_chunk(transcript.id, chunk_index, buffer))

        return chunks

    def _split_paragraphs(self, text: str) -> list[str]:
        parts = re.split(r"\n\s*\n", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _split_oversized(self, transcript_id: str, text: str, start_index: int) -> list[Chunk]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks: list[Chunk] = []
        buffer: list[str] = []
        buffer_tokens = 0
        idx = start_index

        for sentence in sentences:
            sent_tokens = self.count_tokens(sentence)
            if buffer_tokens + sent_tokens > self.chunk_size and buffer:
                chunks.append(self._make_chunk(transcript_id, idx, buffer))
                idx += 1
                buffer, buffer_tokens = [sentence], sent_tokens
            else:
                buffer.append(sentence)
                buffer_tokens += sent_tokens

        if buffer:
            chunks.append(self._make_chunk(transcript_id, idx, buffer))
        return chunks

    def _tail_overlap(self, paragraphs: list[str]) -> str:
        combined = "\n\n".join(paragraphs)
        tokens = self.encoding.encode(combined)
        if len(tokens) <= self.chunk_overlap:
            return combined
        return self.encoding.decode(tokens[-self.chunk_overlap :])

    def _make_chunk(self, transcript_id: str, index: int, paragraphs: list[str]) -> Chunk:
        text = "\n\n".join(paragraphs)
        return Chunk(
            id=f"{transcript_id}_chunk_{index:04d}",
            transcript_id=transcript_id,
            index=index,
            text=text,
            token_count=self.count_tokens(text),
            metadata={"paragraph_count": len(paragraphs)},
        )
