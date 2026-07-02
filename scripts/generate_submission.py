from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_recruiter import RankingEngine


def main() -> None:
    engine = RankingEngine()
    engine.load_dataset()
    output = engine.export_submission("artifacts/redrob_submission.csv")
    print(output)


if __name__ == "__main__":
    main()
