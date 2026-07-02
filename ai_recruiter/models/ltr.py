from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any


NUMERIC_FEATURES = [
    "semantic",
    "experience",
    "behavior",
    "growth",
    "compensation",
    "availability",
    "semantic_overlap",
    "production_depth",
    "leadership",
    "title_penalty",
    "retrieval_score",
]


@dataclass
class LearningToRankModel:
    """Persistable ranking model using engineered candidate/job pair features."""

    model: Any | None = None
    feature_names: list[str] | None = None
    metadata: dict[str, Any] | None = None

    def available(self) -> bool:
        return self.model is not None

    def predict(self, rows: list[dict[str, float]]) -> list[float]:
        if self.model is None:
            return [0.0 for _ in rows]
        matrix = [[row.get(name, 0.0) for name in self.feature_names or []] for row in rows]
        return list(self.model.predict(matrix))

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            pickle.dump(
                {
                    "model": self.model,
                    "feature_names": self.feature_names,
                    "metadata": self.metadata or {},
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "LearningToRankModel":
        source = Path(path)
        with source.open("rb") as handle:
            payload = pickle.load(handle)
        return cls(
            model=payload.get("model"),
            feature_names=payload.get("feature_names"),
            metadata=payload.get("metadata") or {},
        )

    @classmethod
    def train(
        cls,
        rows: list[dict[str, float]],
        labels: list[float],
        feature_names: list[str] | None = None,
    ) -> "LearningToRankModel":
        from sklearn.ensemble import HistGradientBoostingRegressor

        chosen = feature_names or NUMERIC_FEATURES
        matrix = [[row.get(name, 0.0) for name in chosen] for row in rows]
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_depth=4,
            max_iter=250,
            random_state=42,
        )
        model.fit(matrix, labels)
        return cls(
            model=model,
            feature_names=chosen,
            metadata={"trainer": "HistGradientBoostingRegressor", "row_count": len(rows)},
        )
