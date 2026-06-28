"""RAG pipeline with GPT-4 for meeting transcript analysis."""

import json

from openai import OpenAI

from config_backend import settings
from models_backend import MeetingSummary, QueryResponse, RetrievalResult, Transcript
from service_embeddings import EmbeddingService
from store_vectorstore import VectorStore

SUMMARY_SYSTEM_PROMPT = """You are an expert meeting analyst. Given a meeting transcript,
produce a structured JSON summary with these fields:
- executive_summary: 2-3 sentence overview
- key_decisions: list of decisions made
- action_items: list of action items with owners if mentioned
- participants: list of people mentioned or speaking
- topics: main discussion topics
- follow_ups: items requiring future discussion

Respond ONLY with valid JSON matching this schema."""

RAG_SYSTEM_PROMPT = """You are NoteFlow_edge_pro, an AI assistant that answers questions
about meeting transcripts. Use ONLY the provided context chunks to answer.
If the answer is not in the context, say you don't have enough information.
Cite specific details from the context. Be concise and actionable."""


class RAGService:
    def __init__(
        self,
        vector_store: VectorStore | None = None,
        embedding_service: EmbeddingService | None = None,
        gpt_model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.vector_store = vector_store or VectorStore()
        self.embeddings = embedding_service or EmbeddingService()
        self.gpt_model = gpt_model or settings.gpt_model
        self.client = OpenAI(api_key=api_key or settings.openai_api_key or None)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        transcript_id: str | None = None,
    ) -> list[RetrievalResult]:
        query_embedding = self.embeddings.embed_query(query)
        return self.vector_store.query(query_embedding, top_k=top_k, transcript_id=transcript_id)

    def _build_context(self, results: list[RetrievalResult]) -> str:
        if not results:
            return "No relevant context found."
        parts = []
        for i, r in enumerate(results, 1):
            parts.append(f"[Source {i} | transcript={r.transcript_id} | score={r.score}]\n{r.text}")
        return "\n\n---\n\n".join(parts)

    def query(
        self,
        question: str,
        top_k: int = 5,
        transcript_id: str | None = None,
    ) -> QueryResponse:
        sources = self.retrieve(question, top_k=top_k, transcript_id=transcript_id)
        context = self._build_context(sources)

        response = self.client.chat.completions.create(
            model=self.gpt_model,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
            temperature=0.2,
        )
        answer = response.choices[0].message.content or ""
        return QueryResponse(
            question=question,
            answer=answer.strip(),
            sources=sources,
            model=self.gpt_model,
        )

    def summarize_transcript(self, transcript: Transcript) -> MeetingSummary:
        response = self.client.chat.completions.create(
            model=self.gpt_model,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Meeting title: {transcript.title}\n\nTranscript:\n{transcript.full_text}",
                },
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        data = json.loads(raw)

        return MeetingSummary(
            transcript_id=transcript.id,
            title=transcript.title,
            executive_summary=data.get("executive_summary", ""),
            key_decisions=data.get("key_decisions", []),
            action_items=data.get("action_items", []),
            participants=data.get("participants", []),
            topics=data.get("topics", []),
            follow_ups=data.get("follow_ups", []),
        )

    def batch_review_notes(self, transcript_ids: list[str] | None = None) -> list[MeetingSummary]:
        """Generate summaries across multiple indexed transcripts."""
        ids = transcript_ids or self.vector_store.list_transcript_ids()
        summaries: list[MeetingSummary] = []
        for tid in ids:
            results = self.vector_store.query(
                self.embeddings.embed_query("full meeting summary"),
                top_k=20,
                transcript_id=tid,
            )
            combined_text = "\n\n".join(r.text for r in results)
            pseudo = Transcript(id=tid, title=tid, source_file="", full_text=combined_text)
            summaries.append(self.summarize_transcript(pseudo))
        return summaries
