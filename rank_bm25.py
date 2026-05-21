"""Tiny fallback for rank_bm25.BM25Okapi used in tests/offline demos.

If the real `rank-bm25` package is installed, projects normally import that
package. This local fallback implements the small API this repo needs
(`BM25Okapi(corpus).get_scores(query_tokens)`) so unit tests can run in minimal
environments too.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import numpy as np


class BM25Okapi:
    def __init__(self, corpus, k1: float = 1.5, b: float = 0.75):
        self.corpus = [list(doc) for doc in corpus]
        self.k1 = k1
        self.b = b
        self.doc_len = np.array([len(doc) for doc in self.corpus], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
        self.term_freqs = [Counter(doc) for doc in self.corpus]
        df = defaultdict(int)
        for tf in self.term_freqs:
            for term in tf:
                df[term] += 1
        n = len(self.corpus)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def get_scores(self, query_tokens):
        scores = np.zeros(len(self.corpus), dtype=float)
        if not self.corpus:
            return scores
        for term in query_tokens:
            idf = self.idf.get(term, 0.0)
            for i, tf in enumerate(self.term_freqs):
                f = tf.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0))
                scores[i] += idf * f * (self.k1 + 1) / denom
        return scores
