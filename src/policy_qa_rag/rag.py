"""Retrieval-augmented policy Q&A with cited answers."""

import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from google import genai
from google.genai.errors import ClientError, ServerError

from policy_qa_rag.config import Settings
from policy_qa_rag.store import retrieve

logger = logging.getLogger(__name__)

_REFUSAL_ANSWER = "I don't know — no policy documents scored high enough to answer this question."
_CITATION_PATTERN = re.compile(r"\[([^\]]+)\]")
_RETRY_ATTEMPTS = 3
_RETRY_BACKOFFS = (2, 4)
_FALLBACK_ERROR_CODES = (404, 429)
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


def _candidate_models(settings: Settings) -> list[str]:
    """Return the ordered, deduplicated list of models to try."""
    models = [
        model for model in (settings.llm_model, *settings.llm_fallback_models) if model
    ]
    return list(dict.fromkeys(models))


def _is_transient_error(error: Exception) -> bool:
    """Return True for 5xx server errors and 429 rate limits worth retrying."""
    return isinstance(error, ServerError) or (
        isinstance(error, ClientError) and error.code == 429
    )


def _is_fallback_error(error: Exception) -> bool:
    """Return True for 503/429/404 failures that justify trying another model."""
    if isinstance(error, ServerError):
        return True
    return isinstance(error, ClientError) and error.code in _FALLBACK_ERROR_CODES


def _generate_with_model(client: Any, *, model: str, contents: str) -> str:
    """Try one model up to three times with 2s/4s backoff for transient errors."""
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            response = client.models.generate_content(model=model, contents=contents)
            return response.text or ""
        except (ClientError, ServerError) as error:
            if not _is_transient_error(error) or attempt == _RETRY_ATTEMPTS - 1:
                raise
            time.sleep(_RETRY_BACKOFFS[attempt])
    raise AssertionError("unreachable")


_generate_with_retry = _generate_with_model


def _generate_with_fallback(client: Any, *, models: Sequence[str], contents: str) -> str:
    """Try each candidate model in order, logging and skipping fallback-worthy failures."""
    for index, model in enumerate(models):
        try:
            return _generate_with_model(client, model=model, contents=contents)
        except (ClientError, ServerError) as error:
            if not _is_fallback_error(error) or index == len(models) - 1:
                raise
            logger.warning("Model %s failed (%s); trying next fallback model", model, error)
    raise AssertionError("unreachable")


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
    generated = _generate_with_fallback(
        client,
        models=_candidate_models(settings),
        contents=_build_prompt(query, hits),
    )
    answer_text = generated
    refused = answer_text.strip().lower().startswith("i don't know")
    return {
        "answer": answer_text,
        "citations": [] if refused else _extract_citations(answer_text, hits),
        "hits": hits,
        "refused": refused,
    }
