from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chromadb
import pytest

from policy_qa_rag import store
from policy_qa_rag.config import Settings


class _FakeModels:
    def __init__(self, vector_for_text) -> None:
        self.vector_for_text = vector_for_text
        self.batches: list[list[str]] = []

    def embed_content(self, *, model: str, contents: Any) -> SimpleNamespace:
        texts = [contents] if isinstance(contents, str) else list(contents)
        self.batches.append(texts)
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=self.vector_for_text(text)) for text in texts]
        )


def _patch_embeddings(monkeypatch: pytest.MonkeyPatch, vector_for_text) -> _FakeModels:
    models = _FakeModels(vector_for_text)
    monkeypatch.setattr(store.genai, "Client", lambda **_: SimpleNamespace(models=models))
    return models


def _vector(text: str) -> list[float]:
    lowered = text.lower()
    if "leave" in lowered:
        return [1.0, 0.0, 0.0, 0.0]
    if "security" in lowered or "passport" in lowered:
        return [0.0, 1.0, 0.0, 0.0]
    return [0.0, 0.0, 0.0, 1.0]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-key",
        chroma_dir=str(tmp_path / "chroma"),
        docs_dir=str(tmp_path / "docs"),
        collection_name="policy_test",
        chunk_size=1000,
        chunk_overlap=0,
        top_k=5,
        min_score=0.68,
    )


def _write_docs(docs_dir: Path) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "hr_leave.md").write_text(
        "---\ndepartment: HR\nsection: Leave\n---\n# Leave\nEmployees accrue paid leave.",
        encoding="utf-8",
    )
    (docs_dir / "it_security.md").write_text(
        "---\ndepartment: IT\nsection: Security\n---\n# Security\nCarry your passport.",
        encoding="utf-8",
    )


def test_ingest_embeds_and_upserts_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    models = _patch_embeddings(monkeypatch, _vector)
    _write_docs(Path(settings.docs_dir))

    assert store.ingest(settings=settings) == 2
    assert models.batches == [
        [
            "# Leave\nEmployees accrue paid leave.",
            "# Security\nCarry your passport.",
        ]
    ]

    collection = chromadb.PersistentClient(path=settings.chroma_dir).get_collection(
        settings.collection_name
    )
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    assert collection.count() == 2
    assert sorted(stored["ids"]) == ["hr_leave_chunk_0", "it_security_chunk_0"]
    assert stored["metadatas"] == [
        {
            "source": "hr_leave.md",
            "department": "HR",
            "section": "Leave",
            "chunk_index": 0,
        },
        {
            "source": "it_security.md",
            "department": "IT",
            "section": "Security",
            "chunk_index": 0,
        },
    ]
    assert [list(vector) for vector in stored["embeddings"]] == [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]

    assert store.ingest(settings=settings) == 2
    assert collection.count() == 2


def test_retrieve_applies_where_metadata_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _patch_embeddings(monkeypatch, _vector)
    _write_docs(Path(settings.docs_dir))
    store.ingest(settings=settings)

    hits = store.retrieve("security", where={"department": "IT"}, settings=settings)

    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "it_security_chunk_0"
    assert hits[0]["metadata"]["department"] == "IT"
    assert hits[0]["text"] == "# Security\nCarry your passport."
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-3)


def test_retrieve_applies_min_score_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _patch_embeddings(monkeypatch, _vector)
    _write_docs(Path(settings.docs_dir))
    store.ingest(settings=settings)

    all_hits = store.retrieve("leave", min_score=0.0, settings=settings)
    filtered = store.retrieve("leave", min_score=0.9, settings=settings)

    assert [hit["chunk_id"] for hit in all_hits] == [
        "hr_leave_chunk_0",
        "it_security_chunk_0",
    ]
    assert [hit["chunk_id"] for hit in filtered] == ["hr_leave_chunk_0"]
    assert filtered[0]["score"] == pytest.approx(1.0, abs=1e-3)
    assert all_hits[1]["score"] == pytest.approx(0.0, abs=1e-3)

    collection = chromadb.PersistentClient(path=settings.chroma_dir).get_collection(
        settings.collection_name
    )
    raw = collection.query(
        query_embeddings=[_vector("leave")], n_results=2, include=["distances"]
    )
    assert filtered[0]["score"] == round(1.0 - raw["distances"][0][0], 4)
