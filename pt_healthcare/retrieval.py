"""Semantic code retrieval over the Qdrant CPT/HCPCS collections.

Notebook cells 11-14, refactored from module-level globals into a
``CodeRetriever`` object that takes the embedder and Qdrant client by
injection (which also makes it testable without a GPU or a real store).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import pandas as pd

from . import config
from .utils import clean_list

_EMPTY_COLUMNS = ["rank", "score", "code", "text"]


def _empty_candidates() -> pd.DataFrame:
    return pd.DataFrame(columns=_EMPTY_COLUMNS)


def build_medical_query(categorized: Mapping[str, Any]) -> str:
    """Create one semantic-search query from categorizer output.

    Example:
        {
            "medical": ["diagnostic mammogram", "breast imaging"],
            ...
        }
        -> "diagnostic mammogram breast imaging"
    """
    if not isinstance(categorized, dict):
        raise TypeError("`categorized` must be a dictionary.")

    medical_terms = clean_list(categorized.get("medical", []))

    return " ".join(medical_terms).strip()


class CodeRetriever:
    """Embed a query and search a Qdrant collection for candidate codes."""

    def __init__(
        self,
        embed_model: Any,
        client: Any,
        top_k: Optional[int] = None,
    ) -> None:
        self.embed_model = embed_model
        self.client = client
        self.top_k = config.top_k() if top_k is None else top_k

    # ------------------------------------------------------------------
    def retrieve_codes(
        self,
        query: str,
        collection_name: str,
        top_k: Optional[int] = None,
    ) -> pd.DataFrame:
        """Embed ``query``, search a Qdrant collection, and return candidates."""
        if not query or not str(query).strip():
            return _empty_candidates()

        query_vector = self.embed_model.encode(
            str(query).strip(),
            normalize_embeddings=True,
        ).tolist()

        limit = self.top_k if top_k is None else top_k

        hits = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        ).points

        return pd.DataFrame(
            [
                {
                    "rank": rank,
                    "score": float(hit.score),
                    "code": str(hit.payload.get("code", "")).strip(),
                    "text": str(hit.payload.get("text", "")).strip(),
                }
                for rank, hit in enumerate(hits, start=1)
            ]
        )

    # ------------------------------------------------------------------
    def lookup_codes(self, codes: Sequence[str], collection_name: str) -> pd.DataFrame:
        """Fetch codes by exact payload match: one row per requested code.

        A payload filter, not a vector search, so a code returns its own
        descriptor rather than its nearest neighbours. A code the collection does
        not hold comes back with empty ``text`` and score 0.
        """
        wanted = list(dict.fromkeys(str(code).strip().upper() for code in codes if code))

        if not wanted:
            return _empty_candidates()

        from qdrant_client import models

        # The payload may store a numeric CPT code as an int, so match both forms.
        conditions = [
            models.FieldCondition(key="code", match=models.MatchAny(any=wanted)),
        ]
        numeric = [int(code) for code in wanted if code.isdigit()]

        if numeric:
            conditions.append(
                models.FieldCondition(key="code", match=models.MatchAny(any=numeric))
            )

        points, _ = self.client.scroll(
            collection_name=collection_name,
            scroll_filter=models.Filter(should=conditions),
            limit=len(wanted) * 4,
            with_payload=True,
        )

        texts: Dict[str, str] = {}

        for point in points:
            payload = point.payload or {}
            code = str(payload.get("code", "")).strip().upper()
            texts.setdefault(code, str(payload.get("text", "")).strip())

        return pd.DataFrame(
            [
                {
                    "rank": rank,
                    "score": 1.0 if texts.get(code) else 0.0,
                    "code": code,
                    "text": texts.get(code, ""),
                }
                for rank, code in enumerate(wanted, start=1)
            ],
            columns=_EMPTY_COLUMNS,
        )

    def lookup_cpt(self, codes: Sequence[str]) -> pd.DataFrame:
        return self.lookup_codes(codes, config.cpt_collection())

    def lookup_hcpcs(self, codes: Sequence[str]) -> pd.DataFrame:
        return self.lookup_codes(codes, config.hcpcs_collection())

    # ------------------------------------------------------------------
    def retrieve_cpt(self, categorized: Mapping[str, Any], top_k: Optional[int] = None) -> pd.DataFrame:
        """Search the CPT collection using the categorizer's medical entities."""
        query = build_medical_query(categorized)

        if not query:
            return _empty_candidates()

        return self.retrieve_codes(
            query=query,
            collection_name=config.cpt_collection(),
            top_k=top_k,
        )

    # ------------------------------------------------------------------
    def retrieve_hcpcs(self, categorized: Mapping[str, Any], top_k: Optional[int] = None) -> pd.DataFrame:
        """Search the HCPCS collection using the categorizer's medical entities."""
        query = build_medical_query(categorized)

        if not query:
            return _empty_candidates()

        return self.retrieve_codes(
            query=query,
            collection_name=config.hcpcs_collection(),
            top_k=top_k,
        )
