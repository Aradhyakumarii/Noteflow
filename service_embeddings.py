"""OpenAI embedding generation."""

from openai import OpenAI

from config_backend import settings
from models_backend import Chunk


class EmbeddingService:
    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or settings.embedding_model
        self.client = OpenAI(api_key=api_key or settings.openai_api_key or None)

    def embed_text(self, text: str) -> list[float]:
        response = self.client.embeddings.create(input=text, model=self.model)
        return response.data[0].embedding

    def embed_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            response = self.client.embeddings.create(input=texts, model=self.model)
            embeddings.extend(item.embedding for item in response.data)
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        return self.embed_text(query)
