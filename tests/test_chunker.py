from unittest.mock import patch
from retrieval.chunker import chunk_filing, split_into_sections


def test_chunker_enforces_token_limit_and_metadata():
    long_text = "Item 1. Business\n" + ("Revenue grew across cloud and enterprise segments. " * 120)
    with patch("retrieval.chunker.embed_chunks", side_effect=lambda c: c):
        chunks = chunk_filing(long_text, chunk_size=120, overlap=20)

    assert len(chunks) > 1
    assert all(c["token_count"] <= 120 for c in chunks)
    assert all(c["section"] == "Item 1." for c in chunks)
    assert all("chunk_index" in c and "chunk_config" in c for c in chunks)


def test_sec_heading_detection_filters_toc_stubs_and_preserves_sections():
    text = (
        "Table of Contents\n"
        "Item 1. Business ... 4\n"
        "Item 1A. Risk Factors ... 10\n\n"
        "PART I\n"
        "ITEM 1 - Business\n"
        + ("Company builds hardware and software products globally. " * 10)
        + "\n\nITEM 1A — Risk Factors\n"
        + ("Supply chain concentration and foreign exchange risks apply. " * 10)
    )
    sections = split_into_sections(text)
    labels = [label for label, _ in sections]
    assert labels == ["Item 1.", "Item 1A."]


def test_table_rows_are_preserved_without_mid_row_splitting():
    text = (
        "Item 7. Management Discussion\n"
        "Metric | 2025 | 2024\n"
        "Revenue | $100B | $90B\n"
        "Operating Income | $30B | $25B\n"
        "Net Income | $24B | $20B\n"
    )
    with patch("retrieval.chunker.embed_chunks", side_effect=lambda c: c):
        chunks = chunk_filing(text, chunk_size=30, overlap=0)

    assert len(chunks) >= 1
    assert any(c["contains_table"] for c in chunks)
    for c in chunks:
        for line in c["text"].splitlines():
            if " | " in line:
                assert line.count(" | ") == 2


def test_overlap_does_not_cross_section_boundaries():
    text = (
        "Item 1. Business\n"
        + ("Alpha business sentence. " * 25)
        + "\n\nItem 1A. Risk Factors\n"
        + ("Omega risk sentence. " * 25)
    )
    with patch("retrieval.chunker.embed_chunks", side_effect=lambda c: c):
        chunks = chunk_filing(text, chunk_size=40, overlap=10)

    item1a_chunks = [c for c in chunks if c["section"] == "Item 1A."]
    assert item1a_chunks
    assert all("Alpha" not in c["text"] for c in item1a_chunks)


def test_heading_newline_does_not_consume_first_body_line():
    text = "Item 7.\nRevenue was $10 billion.\nOperating costs increased."
    sections = split_into_sections(text)
    assert len(sections) == 1
    assert sections[0][0] == "Item 7."
    assert "Revenue was $10 billion." in sections[0][1]


def test_nonpositive_chunk_size_raises():
    import pytest
    with pytest.raises(ValueError):
        chunk_filing("Item 1. Business\nSome text", chunk_size=0)
