from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from ai_recruiter import RankingEngine


class CandidateWatcher:
    """Simple polling watcher for automatic candidate ingestion."""

    def __init__(self, engine: RankingEngine, dataset_path: str | Path, interval_seconds: int = 30) -> None:
        self.engine = engine
        self.dataset_path = Path(dataset_path)
        self.interval_seconds = interval_seconds
        self._last_mtime = 0.0

    def watch(self, on_refresh: Callable[[int], None] | None = None) -> None:
        while True:
            mtime = self.dataset_path.stat().st_mtime
            if mtime > self._last_mtime:
                count = self.engine.load_dataset(self.dataset_path)
                self._last_mtime = mtime
                if on_refresh is not None:
                    on_refresh(count)
            time.sleep(self.interval_seconds)
