"""Lazily built embedding model and pgvector store (both are expensive to create)."""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector

from config.settings import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    settings = get_settings()
    logger.info("Loading embedding model", extra={"model": settings.embedding_model})
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        # Normalised vectors make cosine distance well-behaved for thresholds.
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_vectorstore() -> PGVector:
    settings = get_settings()
    return PGVector(
        embeddings=get_embeddings(),
        connection=settings.sqlalchemy_url,
        collection_name=settings.vector_collection,
        use_jsonb=True,
    )
