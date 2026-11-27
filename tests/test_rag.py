from types import SimpleNamespace
from typing import Any

import pytest
from google.genai.errors import ClientError, ServerError

from policy_qa_rag import rag
from policy_qa_rag.config import Settings


class _FakeModels:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text)


def _patch_generate(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> tuple[_FakeModels, list[dict[str, Any]]]:
    models = _FakeModels(text)
    client = SimpleNamespace(models=models)
    client_calls: list[dict[str, Any]] = []

    def fake_client(**kwargs: Any) -> SimpleNamespace:
        client_calls.append(kwargs)
        return client

    monkeypatch.setattr(rag.genai, "Client", fake_client)
    return models, client_calls


def _hits() -> list[dict]:
    return [
        {
            "chunk_id": "hr_leave_chunk_0",
            "score": 0.91,
            "metadata": {"department": "HR", "section": "Leave"},
            "text": "Employees accrue 20 paid leave days per year.",
        },
        {
            "chunk_id": "hr_leave_chunk_1",
            "score": 0.82,
            "metadata": {"department": "HR", "section": "Leave"},
            "text": "Unused leave may be carried over up to 5 days.",
        },
    ]


def _settings(llm_model: str = "primary-model") -> Settings:
    return Settings(_env_file=None, gemini_api_key="test-key", llm_model=llm_model)


def test_answer_returns_cited_generation_and_forwards_retrieval_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    hits = _hits()
    retrieve_calls: list[dict[str, Any]] = []

    def fake_retrieve(**kwargs: Any) -> list[dict]:
        retrieve_calls.append(kwargs)
        return hits

    monkeypatch.setattr(rag, "retrieve", fake_retrieve)
    generated = (
        "Employees get 20 days. [hr_leave_chunk_0] "
        "Up to 5 days carry over. [hr_leave_chunk_1]"
    )
    models, client_calls = _patch_generate(monkeypatch, generated)

    result = rag.answer(
        "How much leave do employees get?",
        k=4,
        where={"department": "HR"},
        min_score=0.7,
        settings=settings,
    )

    assert result == {
        "answer": generated,
        "citations": ["hr_leave_chunk_0", "hr_leave_chunk_1"],
        "hits": hits,
        "refused": False,
    }
    assert retrieve_calls == [
        {
            "query": "How much leave do employees get?",
            "k": 4,
            "where": {"department": "HR"},
            "min_score": 0.7,
            "settings": settings,
        }
    ]
    assert client_calls == [{"api_key": "test-key"}]
    assert len(models.calls) == 1
    assert models.calls[0]["model"] == "primary-model"
    prompt = models.calls[0]["contents"]
    assert "ONLY" in prompt
    assert "How much leave do employees get?" in prompt
    assert "[hr_leave_chunk_0]" in prompt
    assert "Employees accrue 20 paid leave days per year." in prompt


def test_answer_extracts_only_known_citations_in_first_mention_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "retrieve", lambda **_: _hits())
    generated = (
        "See [hr_leave_chunk_1] and again [hr_leave_chunk_1]; "
        "also [hr_leave_chunk_0], not [unknown_chunk_9] or [1]."
    )
    models, _ = _patch_generate(monkeypatch, generated)

    result = rag.answer("What is the leave policy?", settings=_settings())

    assert result["answer"] == generated
    assert result["citations"] == ["hr_leave_chunk_1", "hr_leave_chunk_0"]
    assert result["refused"] is False
    assert len(models.calls) == 1


def test_answer_flags_llm_level_refusal_and_clears_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "retrieve", lambda **_: _hits())
    generated = "I don't know. [hr_leave_chunk_0]"
    models, _ = _patch_generate(monkeypatch, generated)

    result = rag.answer("What is the leave policy?", settings=_settings())

    assert result["answer"] == generated
    assert result["citations"] == []
    assert result["hits"] == _hits()
    assert result["refused"] is True
    assert len(models.calls) == 1


def test_answer_refuses_out_of_scope_query_without_calling_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    retrieve_calls: list[dict[str, Any]] = []

    def fake_retrieve(**kwargs: Any) -> list[dict]:
        retrieve_calls.append(kwargs)
        return []

    monkeypatch.setattr(rag, "retrieve", fake_retrieve)

    def fail_client(**kwargs: Any) -> None:
        raise AssertionError("Gemini must not be called when retrieval returns no hits")

    monkeypatch.setattr(rag.genai, "Client", fail_client)

    result = rag.answer("What is the company lunch menu?", settings=settings)

    assert result == {
        "answer": (
            "I don't know — no policy documents scored high enough to answer this question."
        ),
        "citations": [],
        "hits": [],
        "refused": True,
    }
    assert retrieve_calls == [
        {
            "query": "What is the company lunch menu?",
            "k": None,
            "where": None,
            "min_score": None,
            "settings": settings,
        }
    ]


def test_answer_retries_transient_server_error_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    monkeypatch.setattr(rag, "retrieve", lambda **_: _hits())

    generated = "Retried successfully. [hr_leave_chunk_0]"
    attempts: list[dict[str, Any]] = []
    sleep_calls: list[float] = []

    def generate_content(**kwargs: Any) -> SimpleNamespace:
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise ServerError(503, {"message": "UNAVAILABLE", "status": "UNAVAILABLE"})
        return SimpleNamespace(text=generated)

    monkeypatch.setattr(
        rag.genai,
        "Client",
        lambda **_: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    monkeypatch.setattr(rag.time, "sleep", sleep_calls.append)

    result = rag.answer("What is the leave policy?", settings=settings)

    assert result["answer"] == generated
    assert result["citations"] == ["hr_leave_chunk_0"]
    assert result["refused"] is False
    assert len(attempts) == 2
    assert attempts[0] == attempts[1]
    assert sleep_calls == [2]


def test_answer_retries_rate_limit_client_error_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    monkeypatch.setattr(rag, "retrieve", lambda **_: _hits())

    generated = "Rate limit recovered. [hr_leave_chunk_0]"
    attempts: list[dict[str, Any]] = []
    sleep_calls: list[float] = []

    def generate_content(**kwargs: Any) -> SimpleNamespace:
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise ClientError(
                429, {"message": "RESOURCE_EXHAUSTED", "status": "RESOURCE_EXHAUSTED"}
            )
        return SimpleNamespace(text=generated)

    monkeypatch.setattr(
        rag.genai,
        "Client",
        lambda **_: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    monkeypatch.setattr(rag.time, "sleep", sleep_calls.append)

    result = rag.answer("What is the leave policy?", settings=settings)

    assert result["answer"] == generated
    assert result["citations"] == ["hr_leave_chunk_0"]
    assert len(attempts) == 2
    assert sleep_calls == [2]


def test_answer_does_not_retry_non_rate_limit_client_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    monkeypatch.setattr(rag, "retrieve", lambda **_: _hits())

    attempts: list[dict[str, Any]] = []
    sleep_calls: list[float] = []

    def generate_content(**kwargs: Any) -> SimpleNamespace:
        attempts.append(kwargs)
        raise ClientError(400, {"message": "BAD_REQUEST", "status": "INVALID_ARGUMENT"})

    monkeypatch.setattr(
        rag.genai,
        "Client",
        lambda **_: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    monkeypatch.setattr(rag.time, "sleep", sleep_calls.append)

    with pytest.raises(ClientError):
        rag.answer("What is the leave policy?", settings=settings)

    assert len(attempts) == 1
    assert sleep_calls == []


def test_candidate_models_are_ordered_and_deduplicated() -> None:
    settings = Settings(
        _env_file=None,
        llm_model="primary",
        llm_fallback_models=["first", "primary", "second", "first", ""],
    )

    assert rag._candidate_models(settings) == ["primary", "first", "second"]


def test_answer_falls_back_when_primary_exhausts_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        llm_model="primary-model",
        llm_fallback_models=["fallback-model", "unused-model"],
    )
    monkeypatch.setattr(rag, "retrieve", lambda **_: _hits())

    generated = "Fallback answer. [hr_leave_chunk_0]"
    models_used: list[str] = []
    sleep_calls: list[float] = []

    def generate_content(*, model: str, contents: str) -> SimpleNamespace:
        models_used.append(model)
        if model == "primary-model":
            raise ServerError(503, {"message": "UNAVAILABLE", "status": "UNAVAILABLE"})
        return SimpleNamespace(text=generated)

    monkeypatch.setattr(
        rag.genai,
        "Client",
        lambda **_: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    monkeypatch.setattr(rag.time, "sleep", sleep_calls.append)

    result = rag.answer("What is the leave policy?", settings=settings)

    assert result["answer"] == generated
    assert result["citations"] == ["hr_leave_chunk_0"]
    assert models_used == ["primary-model"] * 3 + ["fallback-model"]
    assert sleep_calls == [2, 4]


@pytest.mark.parametrize(
    ("error_code", "primary_attempts", "sleeps"),
    [(404, 1, []), (429, 3, [2, 4])],
    ids=["404", "429"],
)
def test_answer_falls_back_on_explicit_client_error_codes(
    monkeypatch: pytest.MonkeyPatch,
    error_code: int,
    primary_attempts: int,
    sleeps: list[int],
) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        llm_model="primary-model",
        llm_fallback_models=["fallback-model"],
    )
    monkeypatch.setattr(rag, "retrieve", lambda **_: _hits())

    generated = "Fallback answer. [hr_leave_chunk_0]"
    models_used: list[str] = []
    sleep_calls: list[float] = []

    def generate_content(*, model: str, contents: str) -> SimpleNamespace:
        models_used.append(model)
        if model == "primary-model":
            status = "NOT_FOUND" if error_code == 404 else "RESOURCE_EXHAUSTED"
            raise ClientError(error_code, {"message": status, "status": status})
        return SimpleNamespace(text=generated)

    monkeypatch.setattr(
        rag.genai,
        "Client",
        lambda **_: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    monkeypatch.setattr(rag.time, "sleep", sleep_calls.append)

    result = rag.answer("What is the leave policy?", settings=settings)

    assert result["answer"] == generated
    assert result["citations"] == ["hr_leave_chunk_0"]
    assert result["refused"] is False
    assert models_used == ["primary-model"] * primary_attempts + ["fallback-model"]
    assert sleep_calls == sleeps
