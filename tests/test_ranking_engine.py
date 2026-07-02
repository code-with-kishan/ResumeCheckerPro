import unittest

from ai_recruiter import EngineConfig, RankingEngine

SAMPLE_DATASET = "India_runs_data_and_ai_challenge/sample_candidates.json"


class RankingEngineTests(unittest.TestCase):
    def test_job_parser_extracts_core_requirements(self) -> None:
        engine = RankingEngine()
        job = engine.parse_job(
            "Need strong Python, embeddings, vector db, ranking evaluation, and hybrid retrieval in production."
        )
        self.assertTrue("python" in job.must_have or "python" in job.preferred)
        self.assertTrue("retrieval" in job.must_have or "retrieval" in job.preferred)

    def test_rank_default_job_returns_ordered_results(self) -> None:
        engine = RankingEngine(EngineConfig(dataset_path=SAMPLE_DATASET))
        engine.load_dataset()
        ranking = engine.rank_default_job(top_k=5)
        self.assertEqual(len(ranking["results"]), 5)
        self.assertGreaterEqual(ranking["results"][0]["fit_score"], ranking["results"][-1]["fit_score"])
        self.assertEqual(ranking["results"][0]["rank"], 1)


if __name__ == "__main__":
    unittest.main()
