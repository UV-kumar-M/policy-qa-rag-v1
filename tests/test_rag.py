from types import SimpleNamespace
from typing import Any

import pytest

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


def _settings(llm_model: str = "gemini-3.8-flash") -> Settings:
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
    assert models.calls[0]["model"] == "gemini-3.8-flash"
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
