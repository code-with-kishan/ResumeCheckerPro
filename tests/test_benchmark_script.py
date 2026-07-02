import json
import unittest
from pathlib import Path
from subprocess import run


class BenchmarkScriptTests(unittest.TestCase):
    def test_benchmark_script_writes_report(self) -> None:
        report = Path("artifacts/benchmark_full_run.json")
        if report.exists():
            report.unlink()
        result = run(
            [
                "python3",
                "scripts/benchmark_full_run.py",
                "--dataset",
                "India_runs_data_and_ai_challenge/sample_candidates.json",
                "--top-k",
                "10",
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertTrue(report.exists())
        payload = json.loads(report.read_text(encoding="utf-8"))
        self.assertIn("candidate_count", payload)
        self.assertIn("total_seconds", payload)


if __name__ == "__main__":
    unittest.main()
