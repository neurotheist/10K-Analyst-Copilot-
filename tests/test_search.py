"""
Tests for hybrid search.

We build a fake index with hand-crafted "embeddings" (random unit vectors)
to test the search logic without downloading sentence-transformers.
The real embedding step is exercised by the integration script.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import pickle
import tempfile
import numpy as np
import pytest

from src.retrieval.chunker import Chunk
from src.retrieval.search import HybridSearcher, _tokenize_for_bm25


@pytest.fixture
def fake_index(tmp_path):
    """Build a tiny on-disk index with 4 chunks across 2 banks."""
    chunks = [
        Chunk(
            chunk_id="JPM_10K_2024_item_1a_risk_factors_chunk_0",
            ticker="JPM", fiscal_year=2024, form_type="10-K",
            section_id="item_1a_risk_factors", chunk_index=0,
            text="Cybersecurity attacks pose significant risk to our operations and customer data.",
        ),
        Chunk(
            chunk_id="JPM_10K_2024_item_7_mdna_chunk_0",
            ticker="JPM", fiscal_year=2024, form_type="10-K",
            section_id="item_7_mdna", chunk_index=0,
            text="Net interest income increased meaningfully due to higher rates and balance sheet growth.",
        ),
        Chunk(
            chunk_id="BAC_10K_2024_item_1a_risk_factors_chunk_0",
            ticker="BAC", fiscal_year=2024, form_type="10-K",
            section_id="item_1a_risk_factors", chunk_index=0,
            text="Regulatory capital requirements may impact our business strategy and dividend policy.",
        ),
        Chunk(
            chunk_id="BAC_10K_2024_item_7_mdna_chunk_0",
            ticker="BAC", fiscal_year=2024, form_type="10-K",
            section_id="item_7_mdna", chunk_index=0,
            text="Loan growth was modest amid economic uncertainty in commercial real estate.",
        ),
    ]
    # Random normalized embeddings — search by BM25 in tests since we don't load real model
    rng = np.random.default_rng(42)
    embeddings = rng.standard_normal((len(chunks), 8)).astype(np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    # BM25 over real tokens
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi([_tokenize_for_bm25(c.text) for c in chunks])

    index_dir = tmp_path / "search_index"
    index_dir.mkdir()
    np.save(index_dir / "embeddings.npy", embeddings)
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    with open(index_dir / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict()) + "\n")

    return index_dir


def test_searcher_loads_index(fake_index):
    """Searcher should load chunks, embeddings, bm25 from disk."""
    searcher = HybridSearcher(index_dir=fake_index, use_reranker=False)
    assert len(searcher.chunks) == 4
    assert searcher.embeddings.shape == (4, 8)


def test_searcher_filters_by_ticker(fake_index):
    """ticker filter should restrict results to that company."""
    searcher = HybridSearcher(index_dir=fake_index, use_reranker=False)
    # Mock the embedder so we don't try to load the real model
    fake_query_vec = np.ones(8) / np.sqrt(8)
    class FakeEmbedder:
        def encode(self, texts, **kw):
            return np.array([fake_query_vec])
    searcher._embedder = FakeEmbedder()

    results = searcher.search("cybersecurity", ticker="JPM", top_k=10)
    assert len(results) > 0
    assert all(r.chunk.ticker == "JPM" for r in results)


def test_searcher_filters_by_section(fake_index):
    searcher = HybridSearcher(index_dir=fake_index, use_reranker=False)
    class FakeEmbedder:
        def encode(self, texts, **kw):
            return np.array([np.ones(8) / np.sqrt(8)])
    searcher._embedder = FakeEmbedder()

    results = searcher.search("anything", section_id="item_1a_risk_factors", top_k=10)
    assert all(r.chunk.section_id == "item_1a_risk_factors" for r in results)


def test_bm25_finds_exact_terms(fake_index):
    """BM25 should rank chunks containing the exact query term highly."""
    searcher = HybridSearcher(index_dir=fake_index, use_reranker=False)
    candidates = np.arange(len(searcher.chunks))
    hits = searcher._bm25_search("cybersecurity attacks", candidates, top_k=5)
    # The JPM risk factors chunk literally contains "cybersecurity attacks"
    top_chunk = searcher.chunks[hits[0][0]]
    assert "cybersecurity" in top_chunk.text.lower()


def test_rrf_merges_ranked_lists():
    """RRF should give a chunk appearing in both lists a higher score."""
    bm25 = [(0, 5.0), (1, 4.0), (2, 3.0)]
    dense = [(2, 0.9), (0, 0.85), (3, 0.8)]
    merged = HybridSearcher._rrf_merge(bm25, dense)
    merged_ids = [idx for idx, _ in merged]
    # Chunk 0 and 2 appear in both — they should rank above 1 and 3
    assert merged_ids[0] in (0, 2)
    assert merged_ids[1] in (0, 2)


def test_searcher_missing_index_raises(tmp_path):
    """Sensible error if index doesn't exist."""
    with pytest.raises(FileNotFoundError):
        HybridSearcher(index_dir=tmp_path / "nonexistent")
