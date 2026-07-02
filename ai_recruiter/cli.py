from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_recruiter import RankingEngine
from ai_recruiter.data_loader import read_docx_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Recruiter candidate ranking engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    rank = subparsers.add_parser("rank", help="Rank candidates against a job description")
    rank.add_argument("--job-file", type=Path, default=Path("India_runs_data_and_ai_challenge/job_description.docx"))
    rank.add_argument("--top-k", type=int, default=20)
    rank.add_argument("--pool-size", type=int, default=750)
    rank.add_argument("--output-json", type=Path)

    submit = subparsers.add_parser("generate-submission", help="Generate challenge submission CSV")
    submit.add_argument("--output-csv", type=Path, default=Path("artifacts/redrob_submission.csv"))

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    engine = RankingEngine()
    engine.load_dataset()

    if args.command == "rank":
        description = read_docx_text(args.job_file) if args.job_file.suffix == ".docx" else args.job_file.read_text(encoding="utf-8")
        ranking = engine.rank_candidates(description=description, top_k=args.top_k, candidate_pool_size=args.pool_size)
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(ranking, indent=2, ensure_ascii=True, default=str), encoding="utf-8")
        else:
            print(json.dumps(ranking["results"], indent=2, ensure_ascii=True, default=str))
        return

    if args.command == "generate-submission":
        path = engine.export_submission(args.output_csv)
        print(path)


if __name__ == "__main__":
    main()
