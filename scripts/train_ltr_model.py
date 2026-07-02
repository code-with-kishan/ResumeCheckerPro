from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_recruiter import EngineConfig, RankingEngine
from ai_recruiter.models.ltr import LearningToRankModel, NUMERIC_FEATURES


def read_training_rows(path: Path) -> list[dict[str, str]]:
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LTR model from labeled candidate-job pairs")
    parser.add_argument("--labels", required=True, help="CSV/JSON with description,candidate_id,label columns")
    parser.add_argument("--model-out", default="artifacts/models/ltr_model.pkl")
    parser.add_argument("--dataset", default="India_runs_data_and_ai_challenge/candidates.jsonl")
    args = parser.parse_args()

    engine = RankingEngine(EngineConfig(dataset_path=Path(args.dataset)))
    engine.load_dataset()
    rows = read_training_rows(Path(args.labels))

    features: list[dict[str, float]] = []
    labels: list[float] = []
    for row in rows:
        description = row["description"]
        candidate_id = row["candidate_id"]
        label = float(row["label"])
        job = engine.parse_job(description)
        candidate = engine.get_candidate(candidate_id)
        if candidate is None:
            continue
        parsed = engine.get_parsed_candidate(candidate_id)
        feature_row = engine.compute_feature_row(job, candidate, parsed, retrieval_score=0.0)
        features.append(feature_row)
        labels.append(label)

    model = LearningToRankModel.train(features, labels, NUMERIC_FEATURES)
    destination = model.save(args.model_out)
    print(destination)


if __name__ == "__main__":
    main()
