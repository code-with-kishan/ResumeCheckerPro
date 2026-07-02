from __future__ import annotations

import csv
import gzip
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator
from xml.etree import ElementTree as ET
from zipfile import ZipFile


CandidateRecord = dict[str, Any]


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def read_docx_text(path: str | Path) -> str:
    with ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ET.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for paragraph in root.findall(".//w:p", ns):
        texts = [node.text for node in paragraph.findall(".//w:t", ns) if node.text]
        if texts:
            paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def _load_jsonl(path: Path) -> Iterator[CandidateRecord]:
    with _open_text(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _load_json(path: Path) -> Iterator[CandidateRecord]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        yield from payload
        return
    raise ValueError("JSON input must be a list of candidate objects.")


def _load_csv(path: Path) -> Iterator[CandidateRecord]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield row


def _load_sqlite(path: Path, query: str = "SELECT * FROM candidates") -> Iterator[CandidateRecord]:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        for row in connection.execute(query):
            yield dict(row)
    finally:
        connection.close()


def load_candidates(path: str | Path) -> Iterator[CandidateRecord]:
    source = Path(path)
    suffixes = source.suffixes
    if suffixes[-2:] == [".jsonl", ".gz"]:
        yield from _load_jsonl(source)
    elif source.suffix == ".jsonl":
        yield from _load_jsonl(source)
    elif source.suffix == ".json":
        yield from _load_json(source)
    elif source.suffix == ".csv":
        yield from _load_csv(source)
    elif source.suffix in {".sqlite", ".db"}:
        yield from _load_sqlite(source)
    elif source.suffix == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Parquet support requires pandas.") from exc
        frame = pd.read_parquet(source)
        for row in frame.to_dict(orient="records"):
            yield row
    else:
        raise ValueError(f"Unsupported input format: {source}")


@dataclass
class CandidateRepository:
    candidates: list[CandidateRecord]

    @classmethod
    def from_path(cls, path: str | Path) -> "CandidateRepository":
        return cls(list(load_candidates(path)))

    def by_id(self, candidate_id: str) -> CandidateRecord | None:
        for candidate in self.candidates:
            if candidate.get("candidate_id") == candidate_id:
                return candidate
        return None

    def __iter__(self) -> Iterable[CandidateRecord]:
        return iter(self.candidates)
