from pathlib import Path

from policy_qa_rag.chunker import chunk_text, load_and_chunk_docs, parse_frontmatter


def test_parse_frontmatter() -> None:
    text = (
        "---\n"
        "department: HR\n"
        'section: "Leave & Time Off"\n'
        "title: ignored\n"
        "---\n"
        "# Annual Leave\n"
        "Employees receive 20 days."
    )

    metadata, body = parse_frontmatter(text)

    assert metadata == {"department": "HR", "section": "Leave & Time Off"}
    assert body == "# Annual Leave\nEmployees receive 20 days."
    assert parse_frontmatter("No frontmatter here.") == ({}, "No frontmatter here.")


def test_chunk_text_overlaps() -> None:
    text = "ABCDEFGHIJKLMNOPQRST"
    chunks = chunk_text(text, chunk_size=10, chunk_overlap=3)

    assert chunks == ["ABCDEFGHIJ", "HIJKLMNOPQ", "OPQRST"]
    assert all(len(chunk) <= 10 for chunk in chunks)
    assert chunks[1].startswith(chunks[0][-3:])


def test_load_and_chunk_docs_deterministic_ids(tmp_path: Path) -> None:
    body = "Policy details. " * 8
    (tmp_path / "b_policy.md").write_text(
        f"---\ndepartment: IT\nsection: Security\n---\n{body}", encoding="utf-8"
    )
    (tmp_path / "a_policy.md").write_text(
        f"---\ndepartment: HR\nsection: Leave\n---\n{body}", encoding="utf-8"
    )

    first = load_and_chunk_docs(tmp_path, chunk_size=80, chunk_overlap=20)
    second = load_and_chunk_docs(str(tmp_path), chunk_size=80, chunk_overlap=20)

    assert first == second
    assert [record["id"] for record in first] == [
        "a_policy_chunk_0",
        "a_policy_chunk_1",
        "b_policy_chunk_0",
        "b_policy_chunk_1",
    ]
    assert first[0]["metadata"] == {
        "source": "a_policy.md",
        "department": "HR",
        "section": "Leave",
        "chunk_index": 0,
    }
