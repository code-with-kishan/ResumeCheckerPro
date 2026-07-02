from __future__ import annotations

import pickle
from typing import Any

from ai_recruiter.embeddings import SemanticRetriever


class CandidateIndex:
    def __init__(self, use_sklearn_if_available: bool = True, use_lsa: bool = False) -> None:
        self.retriever = SemanticRetriever(
            use_sklearn_if_available=use_sklearn_if_available,
            use_lsa=use_lsa,
        )
        self.rows_by_id: dict[str, dict[str, Any]] = {}

    def build(self, rows: list[dict[str, Any]], storage_rows: list[dict[str, Any]] | None = None) -> None:
        source_rows = storage_rows or rows
        self.rows_by_id = {row["candidate_id"]: row for row in source_rows}
        self.retriever.fit(rows)

    def upsert(self, row: dict[str, Any]) -> None:
        self.rows_by_id[row["candidate_id"]] = row
        self.retriever.fit(list(self.rows_by_id.values()))

    def search(self, query_text: str, top_k: int) -> list[dict[str, Any]]:
        results = self.retriever.search(query_text, top_k)
        return [self.rows_by_id[candidate_id] | {"_retrieval_score": score} for candidate_id, score in results]

    def serialize(self) -> bytes:
        payload = {
            "rows_by_id": self.rows_by_id,
            "retriever": self.retriever.serialize(),
        }
        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def deserialize(cls, payload: bytes) -> "CandidateIndex":
        data = pickle.loads(payload)
        index = cls()
        index.rows_by_id = data["rows_by_id"]
        index.retriever = SemanticRetriever.deserialize(data["retriever"])
        return index
