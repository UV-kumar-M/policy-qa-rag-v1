from pathlib import Path
from typing import Any

import pytest

from policy_qa_rag import smoke_test
from policy_qa_rag.config import Settings


def _patch_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    questions: list[smoke_test.Question],
    answers: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Replace the live ingest/answer pipeline with fast offline fakes."""
    monkeypatch.setattr(smoke_test, "QUESTIONS", questions)
    monkeypatch.setattr(smoke_test, "LOG_PATH", tmp_path / "smoke_test.log")
    monkeypatch.setattr(smoke_test, "QUERY_DELAY_SECONDS", 0)
    monkeypatch.setattr(smoke_test, "MIN_PASSING", len(questions))
    monkeypatch.setattr(
        smoke_test,
        "Settings",
        lambda: Settings(_env_file=None, gemini_api_key="test-key"),
    )

    ingest_calls: list[dict[str, Any]] = []

    def fake_ingest(**kwargs: Any) -> int:
        ingest_calls.append(kwargs)
        return 20

    answer_calls: list[str] = []

    def fake_answer(*, query: str, settings: Settings) -> dict[str, Any]:
        answer_calls.append(query)
        return answers[query]

    monkeypatch.setattr(smoke_test.store, "ingest", fake_ingest)
    monkeypatch.setattr(smoke_test.rag, "answer", fake_answer)
    return ingest_calls, answer_calls


def test_answerable_question_passes_with_citations_and_expected_keyword(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    question = smoke_test.Question("How many paid annual leave days?", True, "20 days")
    result = {
        "answer": "Full-time employees receive 20 days of leave. [hr_leave_chunk_0]",
        "citations": ["hr_leave_chunk_0"],
        "hits": [{"chunk_id": "hr_leave_chunk_0", "score": 0.91}],
        "refused": False,
    }
    ingest_calls, answer_calls = _patch_pipeline(
        monkeypatch, tmp_path, [question], {question.query: result}
    )

    assert smoke_test.main() == 0
    assert len(ingest_calls) == 1
    assert answer_calls == [question.query]

    log = (tmp_path / "smoke_test.log").read_text(encoding="utf-8").splitlines()
    assert log[-2] == "PASS"
    assert log[-1] == "Summary: 1/1 PASSED"


def test_unanswerable_passes_and_answerable_without_keyword_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    unanswerable = smoke_test.Question("What is the guest Wi-Fi password?", False)
    answerable = smoke_test.Question("What is the learning budget?", True, "$1,000")
    questions = [unanswerable, answerable]
    answers = {
        unanswerable.query: {
            "answer": "I don't know.",
            "citations": [],
            "hits": [],
            "refused": True,
        },
        answerable.query: {
            "answer": "The budget is $500. [hr_budget_chunk_0]",
            "citations": ["hr_budget_chunk_0"],
            "hits": [{"chunk_id": "hr_budget_chunk_0", "score": 0.88}],
            "refused": False,
        },
    }
    _, answer_calls = _patch_pipeline(monkeypatch, tmp_path, questions, answers)

    assert smoke_test.main() == 1
    assert answer_calls == [unanswerable.query, answerable.query]

    log = (tmp_path / "smoke_test.log").read_text(encoding="utf-8").splitlines()
    assert log.count("PASS") == 1
    assert log.count("FAIL") == 1
    assert log[3] == "PASS"
    assert log[7] == "FAIL"
    assert log[-1] == "Summary: 1/2 PASSED"
