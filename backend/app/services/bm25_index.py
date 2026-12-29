"""Pure-Python BM25Okapi keyword retriever for hybrid evidence retrieval."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

from app.services.embeddings import tokenize


@dataclass
class BM25Hit:
    chunk_id: str
    score: float


class BM25Index:
    """Lightweight BM25Okapi implementation with zero external dependencies."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._doc_ids: List[str] = []
        self._term_freqs: List[Counter] = []
        self._doc_lens: List[int] = []
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 0.0

    def build(self, docs: List[tuple[str, str]]) -> None:
        """Build index from list of (chunk_id, text)."""
        self._doc_ids = []
        self._term_freqs = []
        self._doc_lens = []
        df: Counter = Counter()

        for cid, text in docs:
            tokens = tokenize(text, remove_stopwords=True)
            tf = Counter(tokens)
            self._doc_ids.append(cid)
            self._term_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf.keys():
                df[term] += 1

        n = len(self._doc_ids)
        self._avgdl = (sum(self._doc_lens) / n) if n > 0 else 0.0
        self._idf = {}
        for term, freq in df.items():
            # Standard BM25+ smoothed IDF so single-document corpora never return 0
            self._idf[term] = math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, top_k: int = 10) -> List[BM25Hit]:
        if not self._doc_ids or self._avgdl == 0.0:
            return []
        q_tokens = tokenize(query, remove_stopwords=True)
        if not q_tokens:
            return []

        scores: List[BM25Hit] = []
        for idx, cid in enumerate(self._doc_ids):
            tf = self._term_freqs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(qt, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append(BM25Hit(chunk_id=cid, score=round(score, 6)))

        scores.sort(key=lambda h: h.score, reverse=True)
        return scores[:top_k]
