"""Live smoke test for the cited policy Q&A pipeline."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from policy_qa_rag import rag, store
from policy_qa_rag.config import Settings

LOG_PATH = Path("logs/smoke_test.log")
MIN_PASSING = 11
QUERY_DELAY_SECONDS = 1.0


@dataclass(frozen=True)
class Question:
    """A smoke-test query, its answerability, and an expected answer keyword."""

    query: str
    answerable: bool
    expected_keyword: str = ""

    def __getitem__(self, key: str) -> str | bool:
        if key == "query":
            return self.query
        if key == "answerable":
            return self.answerable
        if key == "expected_keyword":
            return self.expected_keyword
        raise KeyError(key)

    def __str__(self) -> str:
        return self.query


QUESTIONS: list[Question] = [
    Question(
        "How many paid annual leave days do full-time employees receive each year?",
        True,
        "20 days",
    ),
    Question("How many days per week may employees work remotely?", True, "2 days"),
    Question("What is the annual learning budget per employee?", True, "$1,000"),
    Question(
        "Which VPN client is required for remote access to internal repositories?",
        True,
        "WireGuard",
    ),
    Question(
        "Is two-factor authentication mandatory for company laptops, email, and GitHub accounts?",
        True,
        "two-factor authentication",
    ),
    Question(
        "Within how many hours must a lost company laptop be reported to IT Security?",
        True,
        "2 hours",
    ),
    Question("What is the nightly hotel cap for reimbursable business travel?", True, "$180"),
    Question("What is the daily meal allowance cap during business travel?", True, "$60"),
    Question("When are salaries processed?", True, "last working day"),
    Question("How must employees wear their access badges inside the building?", True, "visibly"),
    Question("When do temporary visitor passes expire?", True, "6:00 PM"),
    Question(
        "How long are unclaimed meeting room bookings held before release?",
        True,
        "10 minutes",
    ),
    Question("What is the guest Wi-Fi password for the office?", False),
    Question("Who won the 2025 company sales award?", False),
    Question("What is the name of the CEO's dog?", False),
]


def _emit(message: str, log: TextIO) -> None:
    """Write one line to both stdout and the smoke-test log file."""
    print(message)
    log.write(f"{message}\n")


def _format_hits(hits: list[dict]) -> str:
    """Format retrieved hits as ``(chunk_id, score)`` pairs."""
    if not hits:
        return "none"
    return ", ".join(f"({hit['chunk_id']}, {hit['score']})" for hit in hits)


def _passed(question: Question, result: dict) -> bool:
    """Score an answerable answer for citations/keyword, or a refusal for out-of-scope."""
    refused = bool(result.get("refused", False))
    if not question.answerable:
        return refused
    answer = str(result.get("answer", ""))
    return (
        not refused
        and bool(result.get("citations"))
        and question.expected_keyword.casefold() in answer.casefold()
    )


def run(
    questions: Sequence[Question] | None = None,
    *,
    log_path: Path | str | None = None,
    answer_fn: Callable[..., dict] | None = None,
    settings: Settings | None = None,
) -> int:
    """Run ``questions``, log each result, and return the passing count."""
    if questions is None:
        questions = QUESTIONS
    path = Path(LOG_PATH if log_path is None else log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")

    if answer_fn is None:
        answer_fn = rag.answer
    if settings is None:
        settings = Settings()

    passed = 0
    with path.open("a", encoding="utf-8") as log:
        for index, question in enumerate(questions):
            if index:
                time.sleep(QUERY_DELAY_SECONDS)
            result = answer_fn(query=question.query, settings=settings)
            success = _passed(question, result)
            passed += int(success)
            _emit(f"Query: {question.query}", log)
            _emit(f"Retrieved: {_format_hits(result.get('hits', []))}", log)
            _emit(f"Answer: {result.get('answer', '')}", log)
            _emit("PASS" if success else "FAIL", log)
        _emit(f"Summary: {passed}/{len(questions)} PASSED", log)
    return passed


def main() -> int:
    """Ingest the policy corpus and run the full smoke test."""
    settings = Settings()
    store.ingest(settings=settings)
    passed = run(settings=settings)
    return 0 if passed >= MIN_PASSING else 1


if __name__ == "__main__":
    raise SystemExit(main())
