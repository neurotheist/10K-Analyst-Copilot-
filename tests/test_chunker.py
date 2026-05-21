"""Tests for the chunker."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.filing_parser import Section
from src.retrieval.chunker import chunk_section, chunk_sections


def _make_section(text: str, ticker="JPM", fiscal_year=2024, section_id="item_1a_risk_factors"):
    return Section(
        ticker=ticker,
        fiscal_year=fiscal_year,
        form_type="10-K",
        section_id=section_id,
        text=text,
        char_count=len(text),
    )


def test_chunk_section_small_input_one_chunk():
    """A small section becomes one chunk."""
    s = _make_section("This is a short risk factor. It mentions one thing only. " * 5)
    chunks = chunk_section(s, max_chars=2000)
    assert len(chunks) == 1
    assert chunks[0].ticker == "JPM"
    assert chunks[0].fiscal_year == 2024
    assert chunks[0].chunk_index == 0


def test_chunk_section_long_input_multiple_chunks():
    """A long section is split into multiple chunks."""
    paragraphs = ["Paragraph " + str(i) + " " + ("word " * 100) for i in range(20)]
    text = "\n\n".join(paragraphs)
    s = _make_section(text)
    chunks = chunk_section(s, max_chars=2000, overlap_chars=200)
    assert len(chunks) > 1
    # Each chunk should be near max_chars
    for c in chunks[:-1]:  # last one may be shorter
        assert len(c.text) <= 2500  # some slack for paragraph boundaries


def test_chunk_ids_are_unique_and_stable():
    """Same input → same IDs."""
    s = _make_section("Some text. " * 500)
    chunks1 = chunk_section(s)
    chunks2 = chunk_section(s)
    ids1 = [c.chunk_id for c in chunks1]
    ids2 = [c.chunk_id for c in chunks2]
    assert ids1 == ids2
    assert len(set(ids1)) == len(ids1), "chunk_ids must be unique"


def test_chunk_id_format():
    s = _make_section("text " * 200, ticker="WFC", fiscal_year=2023, section_id="item_7_mdna")
    chunks = chunk_section(s)
    assert chunks[0].chunk_id == "WFC_10K_2023_item_7_mdna_chunk_0"


def test_tiny_chunks_dropped():
    """Sections shorter than 100 chars get dropped (likely just headers)."""
    s = _make_section("short text")
    chunks = chunk_section(s)
    assert len(chunks) == 0


def test_chunk_sections_combines_multiple():
    """chunk_sections() processes a list."""
    sections = [
        _make_section("Long risk factor text. " * 100, section_id="item_1a_risk_factors"),
        _make_section("Long MD&A text. " * 100, section_id="item_7_mdna"),
    ]
    chunks = chunk_sections(sections)
    section_ids = {c.section_id for c in chunks}
    assert "item_1a_risk_factors" in section_ids
    assert "item_7_mdna" in section_ids
