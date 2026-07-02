from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FeatureStore:
    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    def put(self, candidate_id: str, features: dict[str, Any]) -> None:
        self.records[candidate_id] = features

    def get(self, candidate_id: str) -> dict[str, Any] | None:
        return self.records.get(candidate_id)

    def clear(self) -> None:
        self.records.clear()
