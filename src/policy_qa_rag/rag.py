"""Retrieval-augmented policy Q&A with cited answers."""

import re

from google import genai

from policy_qa_rag.config import Settings
from policy_qa_rag.store import retrieve

_REFUSAL_ANSWER = "I don't know — no policy documents scored high enough to answer this question."
_CITATION_PATTERN = re.compile(r"\[([^\]]+)\]")
_SYSTEM_PROMPT = (
    "Answer the question using ONLY the retrieved policy chunks below. "
    "Do not use outside knowledge. Cite each claim with the exact [chunk_id] "
    "tag of the supporting chunk. If the chunks do not contain the answer, "
    'say "I don\'t know."'
)


def _build_prompt(query: str, hits: list[dict]) -> str:
    """Format the retrieved chunks and question for the generation model."""
    chunks = "\n\n".join(f"[{hit['chunk_id']}]\n{hit['text']}" for hit in hits)
    return f"{_SYSTEM_PROMPT}\n\nQuestion: {query}\n\nPolicy chunks:\n{chunks}\n\nAnswer:"


def _extract_citations(answer: str, hits: list[dict]) -> list[str]:
    """Return unique chunk IDs cited in ``answer``, in order of first mention."""
    valid_ids = {hit["chunk_id"] for hit in hits}
    return list(
        dict.fromkeys(
            candidate.strip()
            for candidate in _CITATION_PATTERN.findall(answer)
            if candidate.strip() in valid_ids
        )
    )


def answer(
    query: str,
    k: int | None = None,
    where: dict | None = None,
    min_score: float | None = None,
    settings: Settings | None = None,
) -> dict:
    """Answer ``query`` from retrieved policy chunks and report its citations."""
    if settings is None:
        settings = Settings()

    hits = retrieve(query=query, k=k, where=where, min_score=min_score, settings=settings)
    if not hits:
        return {
            "answer": _REFUSAL_ANSWER,
            "citations": [],
            "hits": [],
            "refused": True,
        }

    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=_build_prompt(query, hits),
    )
    generated = response.text or ""
    return {
        "answer": generated,
        "citations": _extract_citations(generated, hits),
        "hits": hits,
        "refused": False,
    }
