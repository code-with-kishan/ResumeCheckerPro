from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from ai_recruiter.config import EngineConfig
from ai_recruiter.data_loader import CandidateRepository, read_docx_text
from ai_recruiter.feature_store import FeatureStore, dataset_cache_key, load_pickle, save_pickle
from ai_recruiter.models import LearningToRankModel
from ai_recruiter.preprocessing.normalize import normalize_candidate
from ai_recruiter.ranking.candidate_parser import CandidateProfile, parse_candidate
from ai_recruiter.ranking.explainer import build_reasoning, build_strengths_and_risks
from ai_recruiter.ranking.job_parser import JobProfile, parse_job_description
from ai_recruiter.ranking.scorer import score_candidate
from ai_recruiter.vector_db import CandidateIndex


class RankingEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.reference_date = date.fromisoformat(self.config.reference_date)
        self.repository = CandidateRepository([])
        self.index = CandidateIndex(
            self.config.retrieval.use_sklearn_if_available,
            self.config.retrieval.use_lsa,
        )
        self.feature_store = FeatureStore()
        self.parsed_candidates: dict[str, CandidateProfile] = {}
        self.dataset_loaded = False
        self.last_load_source = "uninitialized"
        self.ltr_model = self._load_ltr_model()

    def _load_ltr_model(self) -> LearningToRankModel | None:
        try:
            if self.config.ltr_model_path.exists():
                return LearningToRankModel.load(self.config.ltr_model_path)
        except Exception:
            return None
        return None

    def load_dataset(self, path: str | Path | None = None) -> int:
        dataset_path = Path(path or self.config.dataset_path)
        backend_hint = "sklearn" if self.config.retrieval.use_sklearn_if_available else "stdlib"
        cache_key = dataset_cache_key(dataset_path, self.config.reference_date, backend_hint)
        index_path = self.config.cache_dir / f"{cache_key}_index.pkl"
        parsed_path = self.config.cache_dir / f"{cache_key}_parsed.pkl"

        cached_index = load_pickle(index_path)
        cached_parsed = load_pickle(parsed_path)
        if cached_index is not None and cached_parsed is not None:
            self.index = CandidateIndex.deserialize(cached_index)
            self.repository = CandidateRepository(list(self.index.rows_by_id.values()))
            self.parsed_candidates = cached_parsed
            self.dataset_loaded = True
            self.last_load_source = "cache"
            return len(self.repository.candidates)

        rows = [normalize_candidate(row, self.reference_date) for row in CandidateRepository.from_path(dataset_path).candidates]
        deduplicated: dict[str, dict[str, Any]] = {}
        for row in rows:
            deduplicated[row["candidate_id"]] = row
        materialized_rows = list(deduplicated.values())
        self.parsed_candidates = {row["candidate_id"]: parse_candidate(row) for row in materialized_rows}
        compact_rows = [self._compact_candidate_record(row) for row in materialized_rows]
        self.repository = CandidateRepository(compact_rows)
        self.index.build(materialized_rows, storage_rows=compact_rows)
        save_pickle(index_path, self.index.serialize())
        save_pickle(parsed_path, self.parsed_candidates)
        self.dataset_loaded = True
        self.last_load_source = "source"
        return len(self.repository.candidates)

    def parse_job(self, description: str, **kwargs: Any) -> JobProfile:
        return parse_job_description(description, **kwargs)

    def rank_candidates(
        self,
        description: str,
        top_k: int | None = None,
        candidate_pool_size: int | None = None,
        **job_kwargs: Any,
    ) -> dict[str, Any]:
        if not self.dataset_loaded:
            self.load_dataset()

        top_k = top_k or self.config.retrieval.final_top_k
        candidate_pool_size = candidate_pool_size or self.config.retrieval.candidate_pool_size
        job = self.parse_job(description, **job_kwargs)
        retrieved = self.index.search(job.normalized_text, candidate_pool_size)

        candidate_feature_rows: list[dict[str, float]] = []
        scored_rows: list[dict[str, Any]] = []
        for row in retrieved:
            parsed = self.get_parsed_candidate(row["candidate_id"])
            features = self.compute_feature_row(job, row, parsed, retrieval_score=float(row.get("_retrieval_score", 0.0)))
            candidate_feature_rows.append(features)
            strengths, risks = build_strengths_and_risks(row, features)
            reasoning = build_reasoning(row, features["breakdown"], strengths, risks)
            self.feature_store.put(row["candidate_id"], features)
            scored_rows.append(
                {
                    "candidate_id": row["candidate_id"],
                    "name": row.get("profile", {}).get("anonymized_name"),
                    "current_title": row.get("profile", {}).get("current_title"),
                    "fit_score": round(features["score"] * 100, 2),
                    "breakdown": {key: round(value * 100, 2) for key, value in features["breakdown"].items()},
                    "strengths": strengths,
                    "risks": risks,
                    "reasoning": reasoning,
                    "candidate": row,
                    "feature_snapshot": features,
                }
            )

        if self.ltr_model is not None and self.ltr_model.available():
            ltr_scores = self.ltr_model.predict(candidate_feature_rows)
            for row, ltr_score in zip(scored_rows, ltr_scores, strict=False):
                row["fit_score"] = round(min(100.0, max(0.0, row["fit_score"] * 0.75 + ltr_score * 25.0)), 2)
                row["feature_snapshot"]["ltr_score"] = ltr_score

        scored_rows.sort(key=lambda row: (-row["fit_score"], row["candidate_id"]))
        for index, row in enumerate(scored_rows[:top_k], start=1):
            row["rank"] = index
        shortlisted = scored_rows[:top_k]
        return {
            "job_profile": asdict(job),
            "total_candidates_considered": len(retrieved),
            "results": shortlisted,
        }

    def rank_default_job(self, top_k: int | None = None) -> dict[str, Any]:
        description = read_docx_text(self.config.job_description_path)
        return self.rank_candidates(description=description, top_k=top_k)

    def export_submission(self, output_path: str | Path) -> Path:
        ranking = self.rank_default_job(top_k=100)
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["candidate_id", "rank", "score", "reasoning"])
            writer.writeheader()
            for row in ranking["results"]:
                writer.writerow(
                    {
                        "candidate_id": row["candidate_id"],
                        "rank": row["rank"],
                        "score": f"{row['fit_score'] / 100:.6f}",
                        "reasoning": row["reasoning"],
                    }
                )
        return destination

    def get_candidate(self, candidate_id: str) -> dict[str, Any] | None:
        return self.repository.by_id(candidate_id)

    def get_parsed_candidate(self, candidate_id: str) -> CandidateProfile:
        if candidate_id not in self.parsed_candidates:
            candidate = self.get_candidate(candidate_id)
            if candidate is None:
                raise KeyError(candidate_id)
            self.parsed_candidates[candidate_id] = parse_candidate(candidate)
        return self.parsed_candidates[candidate_id]

    def compute_feature_row(
        self,
        job: JobProfile,
        candidate: dict[str, Any],
        parsed: CandidateProfile,
        retrieval_score: float,
    ) -> dict[str, Any]:
        return score_candidate(
            job=job,
            candidate=candidate,
            parsed=parsed,
            retrieval_score=retrieval_score,
            weights=self.config.weights,
            default_salary_min=self.config.default_salary_min_lpa,
            default_salary_max=self.config.default_salary_max_lpa,
        )

    def save_run_artifacts(self, ranking: dict[str, Any], stem: str = "latest_ranking") -> dict[str, str]:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.config.output_dir / f"{stem}.json"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(ranking, handle, indent=2, ensure_ascii=True, default=str)
        return {"ranking_json": str(json_path)}

    @staticmethod
    def _compact_candidate_record(candidate: dict[str, Any]) -> dict[str, Any]:
        compact_history = []
        for item in candidate.get("career_history", []):
            compact_history.append(
                {
                    "company": item.get("company"),
                    "title": item.get("title"),
                    "start_date": item.get("start_date"),
                    "end_date": item.get("end_date"),
                    "duration_months": item.get("duration_months"),
                    "is_current": item.get("is_current"),
                    "industry": item.get("industry"),
                    "company_size": item.get("company_size"),
                }
            )
        return {
            "candidate_id": candidate["candidate_id"],
            "profile": candidate.get("profile", {}),
            "career_history": compact_history,
            "education": candidate.get("education", []),
            "skills": candidate.get("skills", []),
            "certifications": candidate.get("certifications", []),
            "languages": candidate.get("languages", []),
            "redrob_signals": candidate.get("redrob_signals", {}),
            "_last_active_days": candidate.get("_last_active_days", 9999),
            "_signup_age_days": candidate.get("_signup_age_days", 9999),
            "_token_count": candidate.get("_token_count", 0),
        }
