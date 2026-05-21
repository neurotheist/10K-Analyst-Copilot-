"""
Hybrid search — BM25 (lexical) + dense embeddings + cross-encoder rerank.

WHY HYBRID:
- Dense embeddings (sentence-transformers) catch paraphrases, semantic meaning.
  Great for: "what does the company say about supply chain risks"
- BM25 (lexical) catches exact terms. Critical for finance because exact
  language matters: "CET1 ratio", "Section 174", specific dollar amounts.
- Combining them via Reciprocal Rank Fusion (RRF) usually beats either alone.
- A cross-encoder rerank reads (query, candidate) together for the top N and
  rescores precisely. Slow per pair but only runs on 20-30 candidates.

INDEX FORMAT (on disk in data/search_index/):
- chunks.jsonl       → one Chunk per line
- embeddings.npy     → numpy array, row i is the embedding of chunks[i]
- bm25.pkl           → pickled rank_bm25.BM25Okapi
"""
from __future__ import annotations
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import logging

import numpy as np

from src.retrieval.chunker import Chunk

logger = logging.getLogger(__name__)


INDEX_DIR = Path("data/search_index")
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"  # 768-dim, solid default
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"      # small, fast


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    source: str  # "bm25" | "dense" | "rerank"


def _tokenize_for_bm25(text: str) -> list[str]:
    """Simple lowercase whitespace tokenization for BM25."""
    return [t for t in text.lower().split() if t]


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------
def build_index(chunks: list[Chunk], index_dir: Path = INDEX_DIR) -> None:
    """Embed chunks, build BM25, and persist to disk."""
    from sentence_transformers import SentenceTransformer
    from rank_bm25 import BM25Okapi

    index_dir.mkdir(parents=True, exist_ok=True)

    # 1. Embeddings
    logger.info(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(
        [c.text for c in chunks],
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # so cosine sim = dot product
    )
    np.save(index_dir / "embeddings.npy", embeddings.astype(np.float32))

    # 2. BM25
    logger.info("Building BM25 index...")
    tokenized = [_tokenize_for_bm25(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    # 3. Chunks (with metadata)
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict()) + "\n")

    logger.info(f"Index built: {len(chunks)} chunks in {index_dir}")


# ---------------------------------------------------------------------------
# Searcher
# ---------------------------------------------------------------------------
class HybridSearcher:
    """Loads a built index and serves queries."""

    def __init__(
        self,
        index_dir: Path = INDEX_DIR,
        use_reranker: bool = True,
        embedding_model: str = EMBEDDING_MODEL,
        reranker_model: str = RERANKER_MODEL,
    ):
        self.index_dir = Path(index_dir)
        if not (self.index_dir / "chunks.jsonl").exists():
            raise FileNotFoundError(
                f"No search index at {self.index_dir}. "
                f"Run: python scripts/build_search_index.py"
            )
        self.use_reranker = use_reranker
        self._embedding_model_name = embedding_model
        self._reranker_model_name = reranker_model
        self._embedder = None  # lazy
        self._reranker = None  # lazy
        self._load_index()

    def _load_index(self):
        with open(self.index_dir / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [Chunk(**json.loads(line)) for line in f]
        self.embeddings = np.load(self.index_dir / "embeddings.npy")
        with open(self.index_dir / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        logger.info(f"Loaded {len(self.chunks)} chunks from {self.index_dir}")

    def _embedder_model(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self._embedding_model_name)
        return self._embedder

    def _reranker_model(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self._reranker_model_name)
        return self._reranker

    def _filter_indices(
        self, ticker: Optional[str], fiscal_year: Optional[int],
        section_id: Optional[str],
    ) -> np.ndarray:
        """Return indices of chunks matching the metadata filters."""
        mask = np.ones(len(self.chunks), dtype=bool)
        if ticker:
            mask &= np.array([c.ticker == ticker.upper() for c in self.chunks])
        if fiscal_year:
            mask &= np.array([c.fiscal_year == fiscal_year for c in self.chunks])
        if section_id:
            mask &= np.array([c.section_id == section_id for c in self.chunks])
        return np.where(mask)[0]

    def _dense_search(self, query: str, candidate_idx: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        """Cosine sim over the candidate subset."""
        if len(candidate_idx) == 0:
            return []
        q_emb = self._embedder_model().encode(
            [query], normalize_embeddings=True, convert_to_numpy=True,
        )[0]
        cand_embs = self.embeddings[candidate_idx]
        scores = cand_embs @ q_emb  # cosine since both normalized
        topn = min(top_k, len(scores))
        # Get top-n indices into the candidate subset
        top_positions = np.argpartition(-scores, topn - 1)[:topn]
        top_positions = top_positions[np.argsort(-scores[top_positions])]
        return [(int(candidate_idx[p]), float(scores[p])) for p in top_positions]

    def _bm25_search(self, query: str, candidate_idx: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        """BM25 over candidates."""
        if len(candidate_idx) == 0:
            return []
        tokens = _tokenize_for_bm25(query)
        all_scores = self.bm25.get_scores(tokens)
        cand_scores = all_scores[candidate_idx]
        topn = min(top_k, len(cand_scores))
        top_positions = np.argpartition(-cand_scores, topn - 1)[:topn]
        top_positions = top_positions[np.argsort(-cand_scores[top_positions])]
        return [(int(candidate_idx[p]), float(cand_scores[p])) for p in top_positions]

    @staticmethod
    def _rrf_merge(
        bm25_hits: list[tuple[int, float]],
        dense_hits: list[tuple[int, float]],
        k: int = 60,
    ) -> list[tuple[int, float]]:
        """
        Reciprocal Rank Fusion: standard hybrid combination.
        Score = sum over rankings of 1 / (k + rank). k=60 is the original RRF default.
        Insensitive to score scales — only ranks matter.
        """
        scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(bm25_hits):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        for rank, (idx, _) in enumerate(dense_hits):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])

    def search(
        self,
        query: str,
        ticker: Optional[str] = None,
        fiscal_year: Optional[int] = None,
        section_id: Optional[str] = None,
        top_k: int = 5,
        candidates_per_method: int = 20,
    ) -> list[SearchResult]:
        """End-to-end hybrid search with optional rerank."""
        candidate_idx = self._filter_indices(ticker, fiscal_year, section_id)
        if len(candidate_idx) == 0:
            return []

        dense_hits = self._dense_search(query, candidate_idx, candidates_per_method)
        bm25_hits = self._bm25_search(query, candidate_idx, candidates_per_method)

        merged = self._rrf_merge(bm25_hits, dense_hits)

        # Take more than top_k so the reranker has something to reorder
        rerank_count = min(len(merged), max(top_k * 4, 20))
        candidates = merged[:rerank_count]

        if self.use_reranker and candidates:
            reranker = self._reranker_model()
            pairs = [(query, self.chunks[idx].text) for idx, _ in candidates]
            rerank_scores = reranker.predict(pairs)
            reranked = sorted(
                zip([idx for idx, _ in candidates], rerank_scores),
                key=lambda x: -x[1],
            )[:top_k]
            return [
                SearchResult(chunk=self.chunks[idx], score=float(s), source="rerank")
                for idx, s in reranked
            ]

        return [
            SearchResult(chunk=self.chunks[idx], score=float(s), source="rrf")
            for idx, s in candidates[:top_k]
        ]
