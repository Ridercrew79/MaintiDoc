"""Client Qdrant gérant les collections texte (BGE-M3) et visuelle (CLIP multilingue)."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence
from pathlib import Path

import numpy as np

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        FieldCondition,
        Filter,
        FilterSelector,
        MatchValue,
        PayloadSchemaType,
        PointStruct,
        VectorParams,
    )

    HAS_QDRANT = True
except ImportError:
    HAS_QDRANT = False


def deterministic_point_id(identifiant: str) -> str:
    """Convertit un identifiant textuel d'élément en UUIDv5 compatible Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identifiant))


@dataclass
class _LocalPoint:
    id: str
    vector: List[float]
    payload: Dict[str, Any]


class _InMemoryVectorStore:
    """Store vectoriel en mémoire compatible avec le filtrage pré-recherche si qdrant-client est absent."""

    def __init__(self) -> None:
        self.collections: Dict[str, Dict[str, _LocalPoint]] = {}

    def ensure(self, name: str, recreate: bool = False) -> None:
        if recreate or name not in self.collections:
            self.collections[name] = {}

    def delete_by_doc(self, name: str, doc_id: str) -> None:
        col = self.collections.get(name, {})
        to_del = [pid for pid, pt in col.items() if pt.payload.get("document_id") == doc_id]
        for pid in to_del:
            del col[pid]

    def upsert(self, name: str, pid: str, vector: List[float], payload: Dict[str, Any]) -> None:
        self.collections.setdefault(name, {})[pid] = _LocalPoint(pid, vector, payload)

    @staticmethod
    def _matches_filter(payload: Dict[str, Any], query_filter: Any) -> bool:
        if query_filter is None:
            return True
        must = getattr(query_filter, "must", None) or []
        for cond in must:
            key = getattr(cond, "key", None)
            match_obj = getattr(cond, "match", None)
            if key is None or match_obj is None:
                continue
            val = payload.get(key)
            allowed_any = getattr(match_obj, "any", None)
            if allowed_any is not None:
                allowed_set = set(allowed_any)
                if isinstance(val, (list, tuple, set)):
                    if not (set(val) & allowed_set):
                        return False
                elif val not in allowed_set:
                    return False
            elif hasattr(match_obj, "value") and val != match_obj.value:
                return False
        return True

    def search(self, name: str, query_vector: Sequence[float], query_filter: Any, limit: int) -> List[Dict[str, Any]]:
        col = self.collections.get(name, {})
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-12:
            q = q / q_norm

        scored: List[tuple[float, Dict[str, Any]]] = []
        for pt in col.values():
            if not self._matches_filter(pt.payload, query_filter):
                continue
            v = np.asarray(pt.vector, dtype=np.float32)
            v_norm = float(np.linalg.norm(v))
            score = float(np.dot(q, v / v_norm)) if v_norm > 1e-12 else 0.0
            out = dict(pt.payload)
            out["score"] = score
            scored.append((score, out))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]


class MaintiDocQdrant:
    """Wrapper Qdrant gérant deux collections vectorielles et les index de métadonnées."""

    def __init__(
        self,
        url: Optional[str] = None,
        local_path: Optional[Path | str] = None,
        in_memory: bool = False,
        text_collection: Optional[str] = None,
        visual_collection: Optional[str] = None,
    ) -> None:
        self.text_collection = text_collection or os.getenv(
            "QDRANT_TEXT_COLLECTION", "maintidoc_text"
        )
        self.visual_collection = visual_collection or os.getenv(
            "QDRANT_VISUAL_COLLECTION", "maintidoc_visual"
        )
        self._fallback_store: Optional[_InMemoryVectorStore] = None
        self.client: Any = None

        if not HAS_QDRANT:
            if not in_memory and local_path is None and url is not None:
                raise ImportError("qdrant-client n'est pas installé dans cet environnement.")
            self._fallback_store = _InMemoryVectorStore()
            self.mode = "memory_fallback"
            return

        if in_memory:
            self.client = QdrantClient(":memory:")
            self.mode = "memory"
        elif local_path is not None:
            Path(local_path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(local_path))
            self.mode = "local_disk"
        else:
            qdrant_url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
            api_key = os.getenv("QDRANT_API_KEY") or None
            try:
                client = QdrantClient(url=qdrant_url, api_key=api_key, timeout=5.0)
                client.get_collections()
                self.client = client
                self.mode = "server"
            except Exception:
                fallback = Path(os.getenv("QDRANT_LOCAL_PATH", "data/qdrant_local"))
                fallback.mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=str(fallback))
                self.mode = "local_disk"

    def ensure_collections(
        self,
        text_dim: int = 1024,
        visual_dim: int = 512,
        recreate: bool = False,
    ) -> None:
        """Crée les deux collections Qdrant avec distance cosinus et index payload."""
        if self._fallback_store is not None:
            self._fallback_store.ensure(self.text_collection, recreate=recreate)
            self._fallback_store.ensure(self.visual_collection, recreate=recreate)
            return

        specs = [
            (self.text_collection, text_dim),
            (self.visual_collection, visual_dim),
        ]
        existing = {c.name for c in self.client.get_collections().collections}

        for name, dim in specs:
            if recreate and name in existing:
                self.client.delete_collection(name)
                existing.discard(name)

            if name not in existing:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )
                for field_name, schema in (
                    ("groupes_acces", PayloadSchemaType.KEYWORD),
                    ("document_id", PayloadSchemaType.KEYWORD),
                    ("type_element", PayloadSchemaType.KEYWORD),
                    ("famille", PayloadSchemaType.KEYWORD),
                    ("equipement_id", PayloadSchemaType.KEYWORD),
                    ("page", PayloadSchemaType.INTEGER),
                ):
                    try:
                        self.client.create_payload_index(
                            collection_name=name,
                            field_name=field_name,
                            field_schema=schema,
                        )
                    except Exception:
                        pass

    def delete_document_points(self, document_id: str) -> None:
        """Supprime les points obsolètes d'un document dans les deux collections."""
        if self._fallback_store is not None:
            self._fallback_store.delete_by_doc(self.text_collection, document_id)
            self._fallback_store.delete_by_doc(self.visual_collection, document_id)
            return

        selector = FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            )
        )
        existing = {c.name for c in self.client.get_collections().collections}
        for col in (self.text_collection, self.visual_collection):
            if col in existing:
                self.client.delete(collection_name=col, points_selector=selector)

    def upsert_points(
        self,
        collection_name: str,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        payloads: Sequence[Dict[str, Any]],
        batch_size: int = 64,
    ) -> int:
        """Insère ou met à jour des vecteurs et charges utiles dans Qdrant."""
        if self._fallback_store is not None:
            for eid, vec, payload in zip(ids, vectors, payloads):
                self._fallback_store.upsert(
                    collection_name,
                    deterministic_point_id(str(eid)),
                    list(vec),
                    dict(payload),
                )
            return len(ids)

        total = 0
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            points = [
                PointStruct(
                    id=deterministic_point_id(str(eid)),
                    vector=list(vec),
                    payload=dict(payload),
                )
                for eid, vec, payload in zip(
                    ids[start:end], vectors[start:end], payloads[start:end]
                )
            ]
            self.client.upsert(collection_name=collection_name, points=points)
            total += len(points)
        return total

    def search_vectors(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        query_filter: Filter,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Exécute une recherche vectorielle avec filtrage préalable obligatoire."""
        if self._fallback_store is not None:
            return self._fallback_store.search(
                collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=limit,
            )

        response = self.client.query_points(
            collection_name=collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        results: List[Dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload["score"] = float(point.score)
            results.append(payload)
        return results

    def find_element_payload(self, identifiant: str) -> Optional[Dict[str, Any]]:
        """Recherche les métadonnées d'un élément par son identifiant."""
        if self._fallback_store is not None:
            pid = deterministic_point_id(identifiant)
            for col in (self.visual_collection, self.text_collection):
                pt = self._fallback_store.collections.get(col, {}).get(pid)
                if pt is not None:
                    return dict(pt.payload)
            return None

        for col in (self.visual_collection, self.text_collection):
            try:
                res, _ = self.client.scroll(
                    collection_name=col,
                    scroll_filter=Filter(
                        must=[FieldCondition(key="identifiant", match=MatchValue(value=identifiant))]
                    ),
                    limit=1,
                    with_payload=True,
                )
                if res:
                    return dict(res[0].payload or {})
            except Exception:
                continue
        return None

    def count(self, collection_name: str) -> int:
        if self._fallback_store is not None:
            return len(self._fallback_store.collections.get(collection_name, {}))
        existing = {c.name for c in self.client.get_collections().collections}
        if collection_name not in existing:
            return 0
        return int(self.client.count(collection_name=collection_name).count)
