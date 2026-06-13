"""Qdrant vector search (host/collection from .env)."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from environment import load_env
from services.embeddings import embed_query


def _collection() -> str:
    load_env()
    return os.getenv("QDRANT_COLLECTION", "drug_label_chunks")


def _search_limit() -> int:
    return int(os.getenv("SEMANTIC_SEARCH_LIMIT", "10"))


@lru_cache
def get_qdrant_client() -> QdrantClient:
    load_env()
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    api_key = os.getenv("QDRANT_API_KEY") or None
    if api_key:
        return QdrantClient(url=url, api_key=api_key)
    return QdrantClient(url=url)


def semantic_search(
    query: str,
    *,
    generic_name_norm: str | None = None,
    section_name: str | None = None,
    manufacturer_name: str | None = None,
    label_id: str | None = None,
    limit: int | None = None,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    limit = limit or _search_limit()
    vector = embed_query(query)

    must: list[FieldCondition] = []
    if generic_name_norm:
        must.append(
            FieldCondition(
                key="generic_name_norm",
                match=MatchValue(value=generic_name_norm),
            )
        )
    if section_name:
        must.append(
            FieldCondition(key="section_name", match=MatchValue(value=section_name))
        )
    if manufacturer_name:
        must.append(
            FieldCondition(
                key="manufacturer_name",
                match=MatchValue(value=manufacturer_name),
            )
        )
    if label_id:
        must.append(FieldCondition(key="label_id", match=MatchValue(value=label_id)))

    query_filter = Filter(must=must) if must else None
    client = get_qdrant_client()
    hits = _vector_search(
        client,
        collection_name=_collection(),
        vector=vector,
        query_filter=query_filter,
        limit=limit,
        score_threshold=score_threshold,
    )

    results: list[dict[str, Any]] = []
    for point in hits:
        payload = dict(point.payload or {})
        results.append(
            {
                "score": point.score,
                "chunk_id": str(point.id),
                "label_id": payload.get("label_id"),
                "generic_name_norm": payload.get("generic_name_norm"),
                "manufacturer_name": payload.get("manufacturer_name"),
                "section_name": payload.get("section_name"),
                "text_preview": payload.get("text_preview"),
                "chunk_index": payload.get("chunk_index"),
            }
        )
    return results


def _vector_search(
    client: QdrantClient,
    *,
    collection_name: str,
    vector: list[float],
    query_filter: Filter | None,
    limit: int,
    score_threshold: float | None = None,
) -> list[Any]:
    """qdrant-client >= 1.7 uses query_points; older versions use search."""
    kwargs: dict[str, Any] = {
        "collection_name": collection_name,
        "query_filter": query_filter,
        "limit": limit,
        "with_payload": True,
    }
    if score_threshold is not None:
        kwargs["score_threshold"] = score_threshold

    if hasattr(client, "query_points"):
        response = client.query_points(query=vector, **kwargs)
        return list(response.points)
    return list(
        client.search(
            collection_name=collection_name,
            query_vector=vector,
            **kwargs,
        )
    )
