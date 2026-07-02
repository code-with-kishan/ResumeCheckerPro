from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any


def dataset_cache_key(dataset_path: Path, reference_date: str, backend_hint: str) -> str:
    stat = dataset_path.stat()
    raw = f"{dataset_path.resolve()}::{stat.st_mtime_ns}::{stat.st_size}::{reference_date}::{backend_hint}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_pickle(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
