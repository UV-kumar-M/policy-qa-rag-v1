"""ChromaDB storage and retrieval for policy document chunks."""

from collections.abc import Sequence
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
from google import genai

from policy_qa_rag.chunker import load_and_chunk_docs
from policy_qa_rag.config import Settings

EMBED_BATCH_SIZE = 64


def _embed_texts(texts: Sequence[str], settings: Settings) -> list[list[float]]:
    """Return one Gemini embedding per input text, in input order."""
    client = genai.Client(api_key=settings.gemini_api_key)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = list(texts[start : start + EMBED_BATCH_SIZE])
        response = client.models.embed_content(model=settings.embed_model, contents=batch)
        vectors.extend(list(embedding.values) for embedding in response.embeddings)
    return vectors


def _get_collection(settings: Settings) -> Collection:
    client = chromadb.PersistentClient(path=settings.chroma_dir)
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(docs_dir: Path | str | None = None, settings: Settings | None = None) -> int:
    """Embed and upsert every chunk under ``docs_dir``; return the chunk count."""
    if settings is None:
        settings = Settings()
    source_dir = settings.docs_dir if docs_dir is None else docs_dir

    records = load_and_chunk_docs(source_dir, settings.chunk_size, settings.chunk_overlap)
    if not records:
        return 0

    texts = [record["text"] for record in records]
    embeddings = _embed_texts(texts, settings)
    _get_collection(settings).upsert(
        ids=[record["id"] for record in records],
        embeddings=embeddings,
        documents=texts,
        metadatas=[record["metadata"] for record in records],
    )
    return len(records)


def retrieve(
    query: str,
    k: int | None = None,
    where: dict | None = None,
    min_score: float | None = None,
    settings: Settings | None = None,
) -> list[dict]:
    """Return up to ``k`` hits scored ``1 - cosine_distance`` and above ``min_score``."""
    if settings is None:
        settings = Settings()
    n_results = settings.top_k if k is None else k
    cutoff = settings.min_score if min_score is None else min_score

    [query_embedding] = _embed_texts([query], settings)
    results = _get_collection(settings).query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where,
        include=["distances", "metadatas", "documents"],
    )

    hits = [
        {
            "chunk_id": chunk_id,
            "score": round(1.0 - distance, 4),
            "metadata": metadata,
            "text": document,
        }
        for chunk_id, distance, metadata, document in zip(
            results["ids"][0],
            results["distances"][0],
            results["metadatas"][0],
            results["documents"][0],
            strict=True,
        )
    ]
    return sorted(
        (hit for hit in hits if hit["score"] >= cutoff),
        key=lambda hit: hit["score"],
        reverse=True,
    )
