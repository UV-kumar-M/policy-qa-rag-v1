"""Markdown frontmatter parsing and overlapping text chunking."""

from pathlib import Path

FRONTMATTER_KEYS = ("department", "section")


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Return ``(metadata, body)`` from a markdown document.

    Only the ``department`` and ``section`` frontmatter keys are kept. If no
    closing ``---`` delimiter is present, the whole text is treated as the body.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    end = next(
        (index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---"),
        None,
    )
    if end is None:
        return {}, text

    metadata: dict[str, str] = {}
    for line in lines[1:end]:
        key, separator, value = line.partition(":")
        if separator and key.strip() in FRONTMATTER_KEYS:
            metadata[key.strip()] = value.strip().strip("'\"")

    body = "\n".join(lines[end + 1 :]).strip()
    return metadata, body


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` chars."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


def load_and_chunk_docs(
    docs_dir: Path | str, chunk_size: int, chunk_overlap: int
) -> list[dict]:
    """Load every ``*.md`` file in ``docs_dir`` and return chunk records."""
    records: list[dict] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        frontmatter, body = parse_frontmatter(path.read_text(encoding="utf-8"))
        for index, chunk in enumerate(chunk_text(body, chunk_size, chunk_overlap)):
            records.append(
                {
                    "id": f"{path.stem}_chunk_{index}",
                    "text": chunk,
                    "metadata": {
                        "source": path.name,
                        "department": frontmatter.get("department", ""),
                        "section": frontmatter.get("section", ""),
                        "chunk_index": index,
                    },
                }
            )
    return records
