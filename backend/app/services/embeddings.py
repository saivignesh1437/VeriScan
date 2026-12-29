"""Lazy CPU-friendly embedding engine with Sentence Transformers and deterministic local fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.%-][a-z0-9]+)*")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of", "in",
    "to", "for", "with", "on", "at", "by", "from", "as", "into", "that", "this", "it",
    "its", "and", "or", "but", "if", "then", "than", "so", "such", "can", "could",
    "should", "would", "may", "might", "will", "would", "do", "does", "did", "have",
    "has", "had", "not", "no", "we", "they", "he", "she", "you", "their", "our", "his",
    "her", "which", "who", "whom", "what", "when", "where", "why", "how", "about",
}

LOCAL_DIM = 384  # Matches all-MiniLM-L6-v2 dimensionality for seamless Qdrant compatibility


def tokenize(text: str, *, remove_stopwords: bool = True) -> List[str]:
    tokens = _TOKEN_RE.findall((text or "").lower())
    if remove_stopwords:
        return [t for t in tokens if t not in _STOPWORDS and len(t) > 1 or t.isdigit()]
    return tokens


class LocalHashedEmbedder:
    """Zero-dependency, CPU-only deterministic dense embedder using signed feature hashing.

    Encodes unigrams, bigrams, and character 4-grams so semantic overlap, entity names,
    and numbers project reliably into a normalized 384-d vector space.
    """

    def __init__(self, dim: int = LOCAL_DIM):
        self.dim = dim
        self.name = "local-hashed-ngram-384"

    def _hash_feature(self, feat: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little", signed=False)
        idx = val % self.dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        return idx, sign

    def embed_one(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text, remove_stopwords=True)
        if not tokens:
            return vec.tolist()

        # Unigrams (weighted higher for numbers/years and long domain terms)
        for tok in tokens:
            w = 1.6 if any(ch.isdigit() for ch in tok) else (1.2 if len(tok) >= 6 else 1.0)
            idx, sign = self._hash_feature(f"u:{tok}")
            vec[idx] += sign * w

        # Bigrams (captures entity phrases like "world health", "carbon dioxide")
        for i in range(len(tokens) - 1):
            idx, sign = self._hash_feature(f"b:{tokens[i]}_{tokens[i+1]}")
            vec[idx] += sign * 0.9

        # Subword prefix stems (helps morphology match: "increase" vs "increased")
        for tok in tokens:
            if len(tok) >= 5 and tok.isalpha():
                idx, sign = self._hash_feature(f"p:{tok[:5]}")
                vec[idx] += sign * 0.65

        # Log-damped TF & L2 normalize
        nonzero = np.abs(vec) > 0
        vec[nonzero] = np.sign(vec[nonzero]) * (1.0 + np.log1p(np.abs(vec[nonzero])))
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_many(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_one(t) for t in texts]


class EmbeddingService:
    """Lazy-loading embedding service supporting Sentence Transformers or deterministic local fallback."""

    def __init__(self, backend: str = "auto", model_name: str = "all-MiniLM-L6-v2", allow_download: bool = False):
        self.requested_backend = backend
        self.model_name = model_name
        self.allow_download = allow_download
        self._st_model: Optional[object] = None
        self._st_checked = False
        self._local = LocalHashedEmbedder(dim=LOCAL_DIM)
        self._active_backend = "local-hashed-ngram"
        self._dim = LOCAL_DIM

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def dimension(self) -> int:
        return self._dim

    def _try_load_sentence_transformers(self) -> bool:
        if self._st_checked:
            return self._st_model is not None
        self._st_checked = True
        if self.requested_backend == "local-tfidf":
            return False
        try:
            from sentence_transformers import SentenceTransformer

            kwargs = {"local_files_only": not self.allow_download}
            model = SentenceTransformer(self.model_name, device="cpu", **kwargs)
            self._st_model = model
            self._dim = int(model.get_sentence_embedding_dimension())
            self._active_backend = "sentence-transformers"
            logger.info("Loaded SentenceTransformer model %s (dim=%d)", self.model_name, self._dim)
            return True
        except Exception as exc:
            logger.info(
                "SentenceTransformers unavailable (%s); using lightweight local hashed embeddings.",
                type(exc).__name__,
            )
            self._st_model = None
            self._active_backend = "local-hashed-ngram"
            self._dim = LOCAL_DIM
            return False

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.requested_backend in {"auto", "sentence-transformers"} and self._try_load_sentence_transformers():
            try:
                vecs = self._st_model.encode(  # type: ignore[union-attr]
                    texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    batch_size=16,
                )
                return [v.tolist() for v in vecs]
            except Exception as exc:
                logger.warning("SentenceTransformer encode failed (%s); falling back locally.", exc)
                self._active_backend = "local-hashed-ngram"
        return self._local.embed_many(texts)

    def embed_query(self, query: str) -> List[float]:
        res = self.embed_texts([query])
        return res[0] if res else [0.0] * self._dim


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))
