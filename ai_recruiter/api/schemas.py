from __future__ import annotations

from typing import Any

try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover
    class BaseModel:  # type: ignore[override]
        def __init__(self, **kwargs: Any) -> None:
            for key, value in kwargs.items():
                setattr(self, key, value)

        def model_dump(self) -> dict[str, Any]:
            return self.__dict__.copy()

    def Field(default: Any = None, **_: Any) -> Any:
        return default


class JobRequest(BaseModel):
    title: str = Field(default="Senior AI Engineer — Founding Team")
    description: str
    salary_min_lpa: float | None = None
    salary_max_lpa: float | None = None
    location: str | None = None
    preferred_work_mode: str | None = None


class RankRequest(BaseModel):
    description: str
    top_k: int = Field(default=20)
    candidate_pool_size: int = Field(default=500)


class HealthResponse(BaseModel):
    status: str = "ok"
    dataset_loaded: bool = False
    candidates_indexed: int = 0
