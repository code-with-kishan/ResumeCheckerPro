from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ScoreWeights:
    semantic: float = 0.35
    experience: float = 0.20
    behavior: float = 0.15
    growth: float = 0.10
    compensation: float = 0.10
    availability: float = 0.10


@dataclass(slots=True)
class RetrievalConfig:
    candidate_pool_size: int = 750
    final_top_k: int = 100
    use_sklearn_if_available: bool = True
    use_lsa: bool = False


@dataclass(slots=True)
class EngineConfig:
    dataset_path: Path = Path("India_runs_data_and_ai_challenge/candidates.jsonl")
    job_description_path: Path = Path("India_runs_data_and_ai_challenge/job_description.docx")
    schema_path: Path = Path("India_runs_data_and_ai_challenge/candidate_schema.json")
    output_dir: Path = Path("artifacts")
    cache_dir: Path = Path("artifacts/cache")
    ltr_model_path: Path = Path("artifacts/models/ltr_model.pkl")
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    weights: ScoreWeights = field(default_factory=ScoreWeights)
    reference_date: str = "2026-06-21"
    default_salary_min_lpa: float = 25.0
    default_salary_max_lpa: float = 55.0
