"""Similarity search over the knowledge base."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.vectorstores import VectorStoreRetriever

from config.settings import get_settings
from tools.base import clean_snippet


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: str
    title: str
    content: str
    distance: float

    def as_source(self) -> dict:
        return {
            "id": self.document_id,
            "title": self.title,
            "snippet": clean_snippet(self.content),
            "score": round(1 - self.distance, 3),
        }


def retrieve(query: str, k: int | None = None) -> list[RetrievedChunk]:
    """Top-k chunks, nearest first, with weak matches dropped by distance."""
    from rag.vectorstore import get_vectorstore

    settings = get_settings()
    results = get_vectorstore().similarity_search_with_score(query, k=k or settings.retrieval_k)
    chunks = []
    for doc, distance in results:
        if (
            settings.retrieval_max_distance is not None
            and distance > settings.retrieval_max_distance
        ):
            continue
        chunks.append(
            RetrievedChunk(
                document_id=doc.metadata.get("document_id", "unknown"),
                title=doc.metadata.get("title", ""),
                content=doc.page_content,
                distance=float(distance),
            )
        )
    return chunks


def get_retriever(k: int | None = None) -> VectorStoreRetriever:
    """LangChain retriever interface, used by the evaluation scripts."""
    from rag.vectorstore import get_vectorstore

    return get_vectorstore().as_retriever(search_kwargs={"k": k or get_settings().retrieval_k})
