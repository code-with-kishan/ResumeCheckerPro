from __future__ import annotations

import json
import platform
import resource
import sys
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_recruiter import EngineConfig, RankingEngine
from ai_recruiter.preprocessing.ontology import title_family


def rss_megabytes() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AI Recruiter full ranking pipeline")
    parser.add_argument("--dataset", default="India_runs_data_and_ai_challenge/candidates.jsonl")
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()

    engine = RankingEngine(EngineConfig(dataset_path=Path(args.dataset)))

    overall_start = perf_counter()
    load_start = perf_counter()
    candidate_count = engine.load_dataset()
    load_seconds = perf_counter() - load_start
    after_load_rss_mb = rss_megabytes()

    rank_start = perf_counter()
    ranking = engine.rank_default_job(top_k=args.top_k)
    rank_seconds = perf_counter() - rank_start
    total_seconds = perf_counter() - overall_start
    peak_rss_mb = rss_megabytes()

    results = ranking["results"]
    benchmark = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_count": candidate_count,
        "dataset_path": str(Path(args.dataset)),
        "load_source": engine.last_load_source,
        "load_seconds": round(load_seconds, 3),
        "rank_seconds": round(rank_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "rss_after_load_mb": round(after_load_rss_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "title_families_top_k": dict(Counter(title_family(row["current_title"] or "") for row in results)),
        "top_5": [
            {
                "rank": row["rank"],
                "candidate_id": row["candidate_id"],
                "fit_score": row["fit_score"],
                "title": row["current_title"],
            }
            for row in results[:5]
        ],
    }

    output_dir = ROOT / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "benchmark_full_run.json"
    output_path.write_text(json.dumps(benchmark, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(benchmark, indent=2, ensure_ascii=True))
    print(output_path)


if __name__ == "__main__":
    main()
