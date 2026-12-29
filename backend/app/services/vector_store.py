"""Qdrant local persistent vector store with graceful in-memory numpy fallback."""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

COLLECTION_NAME = "veriscan_chunks"


@dataclass
class VectorHit:
    chunk_id: str
    document_id: str
    score: float


class VectorStore:
    """Manages local Qdrant persistent vector storage with zero-server footprint."""

    def __init__(self, storage_path: Path, dimension: int = 384):
        self.storage_path = Path(storage_path)
        self.dimension = dimension
        self._lock = threading.RLock()
        self._client = None
        self._backend = "uninitialized"
        # Fallback in-memory vectors keyed by chunk_id -> (doc_id, np.ndarray)
        self._mem_vectors: Dict[str, tuple[str, np.ndarray]] = {}
        self._init_client()

    @property
    def backend(self) -> str:
        return self._backend

    def _init_client(self) -> None:
        self.storage_path.mkdir(parents=True, exist_ok=True)
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            self._client = QdrantClient(path=str(self.storage_path))
            collections = [c.name for c in self._client.get_collections().collections]
            if COLLECTION_NAME not in collections:
                self._client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
                )
            self._backend = "qdrant_local"
            logger.info("Initialized Qdrant local persistence at %s", self.storage_path)
        except Exception as exc:
            logger.warning("Qdrant local init failed (%s); using numpy memory vector store.", exc)
            self._client = None
            self._backend = "memory_numpy"

    def _chunk_uuid(self, chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"veriscan.chunk.{chunk_id}"))

    def upsert_chunks(
        self,
        chunk_ids: List[str],
        document_id: str,
        vectors: List[List[float]],
        payloads: Optional[List[dict]] = None,
    ) -> None:
        if not chunk_ids or not vectors:
            return
        with self._lock:
            if self._client is not None and self._backend == "qdrant_local":
                try:
                    from qdrant_client.models import PointStruct

                    points = []
                    for i, (cid, vec) in enumerate(zip(chunk_ids, vectors)):
                        payload = {"chunk_id": cid, "document_id": document_id}
                        if payloads and i < len(payloads):
                            payload.update(payloads[i])
                        points.append(PointStruct(id=self._chunk_uuid(cid), vector=vec, payload=payload))
                    self._client.upsert(collection_name=COLLECTION_NAME, points=points)
                    return
                except Exception as exc:
                    logger.warning("Qdrant upsert failed (%s); storing in memory fallback.", exc)

            for cid, vec in zip(chunk_ids, vectors):
                self._mem_vectors[cid] = (document_id, np.array(vec, dtype=np.float32))

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            if self._client is not None and self._backend == "qdrant_local":
                try:
                    from qdrant_client.models import FieldCondition, Filter, MatchValue

                    self._client.delete(
                        collection_name=COLLECTION_NAME,
                        points_selector=Filter(
                            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
                        ),
                    )
                except Exception as exc:
                    logger.warning("Qdrant delete failed for %s: %s", document_id, exc)
            for cid in [k for k, (did, _) in self._mem_vectors.items() if did == document_id]:
                self._mem_vectors.pop(cid, None)

    def clear(self) -> None:
        with self._lock:
            self._mem_vectors.clear()
            if self._client is not None and self._backend == "qdrant_local":
                try:
                    from qdrant_client.models import Distance, VectorParams

                    self._client.delete_collection(COLLECTION_NAME)
                    self._client.create_collection(
                        collection_name=COLLECTION_NAME,
                        vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
                    )
                except Exception as exc:
                    logger.warning("Qdrant clear failed: %s", exc)

    def search(
        self,
        query_vector: List[float],
        *,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
    ) -> List[VectorHit]:
        if not query_vector:
            return []
        with self._lock:
            if self._client is not None and self._backend == "qdrant_local":
                try:
                    from qdrant_client.models import FieldCondition, Filter, MatchAny

                    qfilter = None
                    if document_ids:
                        qfilter = Filter(
                            must=[FieldCondition(key="document_id", match=MatchAny(any=document_ids))]
                        )
                    response = self._client.query_points(
                        collection_name=COLLECTION_NAME,
                        query=query_vector,
                        query_filter=qfilter,
                        limit=top_k,
                    )
                    hits: List[VectorHit] = []
                    for pt in response.points:
                        pl = pt.payload or {}
                        cid = pl.get("chunk_id")
                        did = pl.get("document_id")
                        if cid and did:
                            hits.append(VectorHit(chunk_id=cid, document_id=did, score=max(0.0, min(1.0, float(pt.score)))))
                    return hits
                except Exception as exc:
                    logger.warning("Qdrant search failed (%s); falling back to memory.", exc)

            if not self._mem_vectors:
                return []
            q = np.array(query_vector, dtype=np.float32)
            qn = float(np.linalg.norm(q))
            if qn == 0:
                return []
            allowed = set(document_ids) if document_ids else None
            scored: List[VectorHit] = []
            for cid, (did, vec) in self._mem_vectors.items():
                if allowed is not None and did not in allowed:
                    continue
                vn = float(np.linalg.norm(vec))
                if vn == 0:
                    continue
                sim = float(np.dot(q, vec) / (qn * vn))
                scored.append(VectorHit(chunk_id=cid, document_id=did, score=max(0.0, min(1.0, sim))))
            scored.sort(key=lambda h: h.score, reverse=True)
            return scored[:top_k]

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
