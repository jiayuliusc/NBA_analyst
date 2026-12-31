"""Shared paths and loaders for the versioned NBA evaluation data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .improved_retrieval import CHUNKS_PATH
from .query_understanding import DATA_PATH


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_questions(path: Path) -> list[dict]:
    questions = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                item.setdefault("id", f"dev-{len(questions) + 1:03d}")
                item.setdefault("answerable", True)
                item.setdefault("reference_facts", [])
                questions.append(item)
    if not questions or len({item["id"] for item in questions}) != len(questions):
        raise ValueError("Expected a nonempty evaluation file with unique question IDs.")
    return questions


def snapshot() -> dict:
    import pandas as pd

    chunks = pd.read_csv(CHUNKS_PATH, usecols=["date"])
    logs = pd.read_csv(DATA_PATH, usecols=["gameDateTimeEst"])

    def details(path, dates):
        dates = pd.to_datetime(dates, errors="raise")
        return {
            "file": path.name,
            "rows": len(dates),
            "from": dates.min().date().isoformat(),
            "through": dates.max().date().isoformat(),
            "sha256": sha256(path),
        }

    return {"evidence": details(CHUNKS_PATH, chunks["date"]), "box_scores": details(DATA_PATH, logs["gameDateTimeEst"])}
