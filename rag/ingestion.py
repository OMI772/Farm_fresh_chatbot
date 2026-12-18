"""Ingest the FarmFresh knowledge base into pgvector.

Usage:
    python -m rag.ingestion            # upsert all documents
    python -m rag.ingestion --reset    # drop the collection first

Chunk ids are deterministic (`<document_id>_<chunk_no>`), so re-running the
ingestion updates chunks in place instead of duplicating them.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import get_settings
from core.logging import setup_logging

logger = logging.getLogger(__name__)

_DOC_ID_RE = re.compile(r"^Document ID:\s*(\S+)", re.MULTILINE)
_TOPIC_RE = re.compile(r"^Topic:\s*(.+)$", re.MULTILINE)
_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def load_documents(directory: Path) -> list[Document]:
    """Read every Markdown file and lift its header fields into metadata."""
    documents = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        doc_id = _DOC_ID_RE.search(text)
        title = _TITLE_RE.search(text)
        topic = _TOPIC_RE.search(text)
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "document_id": doc_id.group(1) if doc_id else path.stem.split("_")[0],
                    "title": title.group(1).strip() if title else path.stem,
                    "topic": topic.group(1).strip() if topic else "",
                    "source": path.name,
                },
            )
        )
    return documents


def split_documents(documents: list[Document], chunk_size: int = 700, overlap: int = 100):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks: list[Document] = []
    ids: list[str] = []
    for document in documents:
        for i, chunk in enumerate(splitter.split_documents([document])):
            chunk.metadata["chunk"] = i
            chunks.append(chunk)
            ids.append(f"{chunk.metadata['document_id']}_{i}")
    return chunks, ids


def run(reset: bool = False) -> int:
    from rag.vectorstore import get_vectorstore

    settings = get_settings()
    documents = load_documents(settings.knowledge_base_dir)
    if not documents:
        raise SystemExit(f"No Markdown documents found in {settings.knowledge_base_dir}")
    chunks, ids = split_documents(documents)

    store = get_vectorstore()
    if reset:
        logger.warning("Dropping collection", extra={"collection": settings.vector_collection})
        store.delete_collection()
        store.create_collection()
    store.add_documents(chunks, ids=ids)
    logger.info(
        "Ingestion complete",
        extra={"documents": len(documents), "chunks": len(chunks)},
    )
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reset", action="store_true", help="Drop the collection first.")
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)
    count = run(reset=args.reset)
    print(f"Ingested {count} chunks into '{settings.vector_collection}'.")


if __name__ == "__main__":
    main()
