import unittest
from pathlib import Path

from ai_recruiter import EngineConfig, RankingEngine
from India_runs_data_and_ai_challenge.validate_submission import validate_submission

SAMPLE_DATASET = "India_runs_data_and_ai_challenge/sample_candidates.json"


class SubmissionExportTests(unittest.TestCase):
    def test_submission_export_produces_valid_csv(self) -> None:
        engine = RankingEngine(EngineConfig(dataset_path=SAMPLE_DATASET))
        engine.load_dataset()
        output = engine.export_submission(Path("artifacts/test_submission.csv"))
        rows = output.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(rows), 51)
        self.assertEqual(rows[0], "candidate_id,rank,score,reasoning")


if __name__ == "__main__":
    unittest.main()
