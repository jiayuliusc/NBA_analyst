"""Validate the frozen query labels against the source logs and evidence text."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path

from .chunking import load_player_logs
from .eval_data import read_questions, sha256, snapshot
from .improved_retrieval import load_chunks

HOLDOUT = Path("data/rag_holdout_v1.jsonl")
DEVELOPMENT = Path("data/retrieval_eval.jsonl")
CATEGORIES = {"player_game", "player_recent", "team_matchup", "season_average", "multi_evidence", "unanswerable"}
UNITS = {"points": "PTS", "rebounds": "REB", "assists": "AST"}


def evidence_target(chunk) -> str | None:
    if chunk.chunk_type == "player-game":
        return f"player_game|{chunk.player}|{chunk.game_id}"
    if chunk.chunk_type == "team-game":
        return f"team_game|{chunk.team}|{chunk.game_id}"
    if chunk.chunk_type == "season-summary":
        return f"season|{chunk.player}|{chunk.team}|{chunk.season}"
    return None


def evidence_supports(fact: dict, chunk) -> bool:
    """Check that an annotated source actually expresses the fact in its NBA context."""
    metric, value = fact["metric"], fact["value"]
    if fact["target"] == evidence_target(chunk):
        if metric == "date":
            return chunk.date == value and value in chunk.text
        if metric == "opponent":
            return chunk.opponent == value and value in chunk.text
        label = metric.removeprefix("avg_").removeprefix("team_")
        return bool(re.search(rf"\b{value:g}(?:\.0)? {label}\b", chunk.text, re.IGNORECASE))
    if not (fact["target"].startswith("player_game|") and metric in UNITS):
        return False
    _, player, game = fact["target"].split("|")
    if chunk.game_id != game or chunk.chunk_type not in {"game-level", "team-game"}:
        return False
    return bool(re.search(rf"{re.escape(player)}(?: \([^)]+\))?: [^;]*?\b{value:g} {UNITS[metric]}\b", chunk.text))


def raw_value(fact: dict, logs):
    kind, *keys = fact["target"].split("|")
    metric = fact["metric"]
    if kind == "player_game":
        name, game = keys
        rows = logs[logs.player.eq(name) & logs.game_id.eq(game)]
        if len(rows) != 1 or name != fact["subject"] or rows.iloc[0].date != fact["scope"]:
            raise ValueError(f"Unexpected player row for {fact['target']}.")
        return rows.iloc[0][metric]
    if kind == "team_game":
        team, game = keys
        rows = logs[logs.team.eq(team) & logs.game_id.eq(game)]
        if rows.empty or team != fact["subject"] or rows.iloc[0].date != fact["scope"]:
            raise ValueError(f"Unexpected team rows for {fact['target']}.")
        return rows[metric.removeprefix("team_")].sum()
    if kind == "season":
        player, team, season = keys
        rows = logs[logs.player.eq(player) & logs.team.eq(team) & logs.season.eq(season)]
        if rows.empty or player != fact["subject"] or season != fact["scope"]:
            raise ValueError(f"Unexpected season rows for {fact['target']}.")
        return float(f"{rows[metric.removeprefix('avg_')].mean():.1f}")
    raise ValueError(f"Unknown fact target {fact['target']}.")


def validate(path: Path = HOLDOUT, development: Path = DEVELOPMENT) -> dict:
    questions = read_questions(path)
    dev = read_questions(development)
    chunks = load_chunks().set_index("chunk_id", drop=False)
    logs = load_player_logs()
    anchor = str(logs.date.max())
    counts = Counter(item["category"] for item in questions)
    if counts != dict.fromkeys(CATEGORIES, 8):
        raise ValueError(f"Expected 8 questions in all 6 categories, got {counts}.")
    dev_targets = {
        evidence_target(chunks.loc[chunk_id])
        for item in dev for chunk_id in item["relevant_chunk_ids"]
    }
    seen_questions = {" ".join(item["question"].lower().split()) for item in dev}
    seen_targets = set()
    for item in questions:
        label = item["id"]
        wording = " ".join(item["question"].lower().split())
        anchor_date = date.fromisoformat(item["as_of_date"])
        if anchor_date.isoformat() != anchor or wording in seen_questions or not wording:
            raise ValueError(f"{label}: unexpected time anchor or duplicate question.")
        seen_questions.add(wording)
        target = item["target_key"]
        if target in seen_targets or target in dev_targets:
            raise ValueError(f"{label}: duplicate development or holdout target: {target}.")
        facts = item["reference_facts"]
        relevant = set(item["relevant_chunk_ids"])
        if type(item["answerable"]) is not bool or item["answerable"] != (item["category"] != "unanswerable"):
            raise ValueError(f"{label}: category and answerability disagree.")
        if not item["answerable"]:
            if facts or relevant or not item.get("unanswerable_reason"):
                raise ValueError(f"{label}: missing or inconsistent refusal label.")
            if target.startswith("missing_player|"):
                _, name, day, opponent = target.split("|")
                rows = logs[logs.player.eq(name) & logs.date.eq(day)]
                if opponent != "*":
                    rows = rows[rows.opponent.eq(opponent)]
                if not rows.empty:
                    raise ValueError(f"{label}: unexpected matching player row for {target}.")
            seen_targets.add(target)
            continue
        fact_targets = {fact["target"] for fact in facts}
        if item["category"] == "multi_evidence":
            if not 2 <= len(fact_targets) <= 5 or target != "multi|" + "+".join(sorted(fact_targets)):
                raise ValueError(f"{label}: invalid multi-evidence targets.")
        elif fact_targets != {target}:
            raise ValueError(f"{label}: facts do not describe the target.")
        if fact_targets & (seen_targets | dev_targets):
            raise ValueError(f"{label}: a fact reuses a development or prior holdout target.")
        seen_targets.update(fact_targets | {target})
        if relevant != {source for fact in facts for source in fact["supporting_chunk_ids"]}:
            raise ValueError(f"{label}: relevance IDs differ from fact sources.")
        for fact in facts:
            actual = raw_value(fact, logs)
            expected = fact["value"]
            tolerance = fact["tolerance"]
            if not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError(f"{label}: invalid numeric tolerance.")
            matches = actual == expected if isinstance(expected, str) else abs(actual - expected) <= tolerance
            if not matches:
                raise ValueError(f"{label}: {fact['metric']} label differs from original logs.")
            sources = fact["supporting_chunk_ids"]
            if not sources or any(not evidence_supports(fact, chunks.loc[source]) for source in sources):
                raise ValueError(f"{label}: a cited chunk does not support {fact['metric']}.")
            if item["category"] == "player_recent" and str(logs.loc[logs.player.eq(fact["subject"]), "date"].max()) != fact["scope"]:
                raise ValueError(f"{label}: date is not the player's latest through the snapshot.")
    return {"n": len(questions), "counts": dict(counts), "eval_sha256": sha256(path), "snapshot": snapshot()}


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-file", type=Path, default=HOLDOUT)
    parser.add_argument("--development", type=Path, default=DEVELOPMENT)
    args = parser.parse_args()
    print(json.dumps(validate(args.eval_file, args.development), indent=2))


if __name__ == "__main__":
    main()
