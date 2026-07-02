from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_recruiter import RankingEngine
from ai_recruiter.api.schemas import HealthResponse, JobRequest, RankRequest

try:
    from fastapi import FastAPI, File, HTTPException, UploadFile
except ImportError:  # pragma: no cover
    FastAPI = None  # type: ignore[assignment]
    UploadFile = Any  # type: ignore[assignment]
    File = None  # type: ignore[assignment]
    HTTPException = RuntimeError  # type: ignore[assignment]


engine = RankingEngine()


def create_app():
    if FastAPI is None:  # pragma: no cover
        raise RuntimeError("FastAPI is not installed. Install requirements.txt to run the API.")

    app = FastAPI(title="AI Recruiter Candidate Ranking Engine", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", dataset_loaded=engine.dataset_loaded, candidates_indexed=len(engine.repository.candidates))

    @app.post("/upload_dataset")
    async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
        destination = Path("artifacts/uploads") / file.filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(await file.read())
        count = engine.load_dataset(destination)
        return {"status": "loaded", "count": count, "path": str(destination)}

    @app.post("/upload_candidates")
    async def upload_candidates(file: UploadFile = File(...)) -> dict[str, Any]:
        return await upload_dataset(file)

    @app.post("/jobs")
    def create_job(request: JobRequest) -> dict[str, Any]:
        job = engine.parse_job(
            request.description,
            title=request.title,
            salary_min_lpa=request.salary_min_lpa,
            salary_max_lpa=request.salary_max_lpa,
            location=request.location,
            preferred_work_mode=request.preferred_work_mode,
        )
        return {"job_profile": job.__dict__}

    @app.post("/rank_candidates")
    def rank_candidates(request: RankRequest) -> dict[str, Any]:
        return engine.rank_candidates(
            description=request.description,
            top_k=request.top_k,
            candidate_pool_size=request.candidate_pool_size,
        )

    @app.get("/candidate/{candidate_id}")
    def get_candidate(candidate_id: str) -> dict[str, Any]:
        candidate = engine.get_candidate(candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Candidate not found")
        features = engine.feature_store.get(candidate_id)
        return {"candidate": candidate, "features": features}

    return app


app = create_app() if FastAPI is not None else None
