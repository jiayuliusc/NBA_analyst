"""Score structured model claims against box-score labels and supplied evidence."""

from __future__ import annotations

import math
import re
import unicodedata

from .improved_retrieval import EvidenceResult
from .query_understanding import TEAM_ALIASES

CLAIM_METRICS = ("points", "rebounds", "assists", "steals", "blocks")
PLAYER_ALIASES = {
    "steph": "stephen curry",
    "steph curry": "stephen curry",
    "sga": "shai gilgeous alexander",
    "kd": "kevin durant",
    "lebron": "lebron james",
}


def normalized(value) -> str:
    text = unicodedata.normalize("NFKD", str(value).casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def entity(value: str) -> str:
    key = normalized(value)
    return normalized(TEAM_ALIASES.get(key, PLAYER_ALIASES.get(key, key)))


def metric_name(value: str) -> str:
    key = normalized(value).replace(" ", "_")
    return {
        "pts": "points", "reb": "rebounds", "boards": "rebounds", "ast": "assists",
        "stl": "steals", "blk": "blocks", "game_date": "date", "opponent_team": "opponent",
        "ppg": "avg_points", "rpg": "avg_rebounds", "apg": "avg_assists",
        "win_loss": "result",
    }.get(key, key)


def same_value(claimed, expected, tolerance: float = 0) -> bool:
    if isinstance(expected, str):
        return entity(str(claimed)) == entity(expected)
    try:
        actual = float(str(claimed).replace(",", ""))
    except ValueError:
        return False
    return math.isclose(actual, float(expected), rel_tol=0, abs_tol=tolerance)


def parse_generation(text: str) -> tuple[list[dict], bool, list[str]]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    sections = re.split(r"(?im)^\s*(?:\*\*)?final answer(?:\*\*)?:\s*", cleaned, maxsplit=1)
    cleaned = sections[-1].strip()
    if cleaned.upper() == "NO_EVIDENCE":
        return [], True, []
    claims, malformed = [], []
    for line in cleaned.splitlines():
        line = re.sub(r"^\s*(?:[-*]\s+|\d+\.\s+)?", "", line).strip()
        if not line or line.startswith("```") or re.fullmatch(r"[| :\-]+", line):
            continue
        fields = [field.strip(" *`") for field in line.strip("|").split("|")]
        if len(fields) == 5 and normalized(fields[0]) in {"subject", "player", "entity"} and normalized(fields[2]) == "metric":
            continue
        if len(fields) != 5 or not fields[0] or not fields[2] or not fields[3]:
            malformed.append(line)
            continue
        subject, scope, metric, value, sources = fields
        source_ids = re.findall(r"\b[\da-fA-F]{16}\b", sources)
        if sources and not source_ids and normalized(sources) not in {"none", "no citation"}:
            source_ids = [sources]
        claims.append({
            "subject": subject, "scope": scope, "metric": metric_name(metric),
            "value": value, "source_ids": list(dict.fromkeys(source.lower() for source in source_ids)),
        })
    if not claims and not malformed:
        malformed.append("empty response")
    return claims, False, malformed


def _stats(text: str) -> dict[str, float]:
    return {metric: float(value) for value, metric in re.findall(
        r"\b([-+]?\d+(?:\.\d+)?) (points|rebounds|assists|steals|blocks)\b", text
    )}


def source_claims(chunk: EvidenceResult) -> list[dict]:
    """Extract the structured facts present in an evidence unit's existing text."""
    entries = []
    if chunk.chunk_type == "player-game":
        entries.extend((chunk.player, chunk.date, metric, value) for metric, value in _stats(chunk.text).items())
        entries.extend((chunk.player, chunk.date, metric, value) for metric, value in (
            ("date", chunk.date), ("opponent", chunk.opponent), ("team", chunk.team), ("game_id", chunk.game_id)
        ) if value is not None)
        result = re.search(r"\bResult: (Win|Loss)\b", chunk.text)
        if result:
            entries.append((chunk.player, chunk.date, "result", result[1]))
    elif chunk.chunk_type == "season-summary":
        entries.extend((chunk.player, chunk.season, f"avg_{metric}", value)
                       for metric, value in _stats(chunk.text).items())
    elif chunk.chunk_type == "team-game":
        team_stats = _stats(chunk.text.split("Top contributors:")[0])
        entries.extend((chunk.team, chunk.date, f"team_{metric}", value) for metric, value in team_stats.items())
    if chunk.chunk_type in {"team-game", "game-level"}:
        contributors = re.split(r"Top contributors: |Leading player lines: ", chunk.text, maxsplit=1)
        if len(contributors) == 2:
            for player, pts, reb, ast in re.findall(
                r"(?:^|; )([^:;(]+?)(?: \([^)]+\))?: (\d+) PTS, (\d+) REB, (\d+) AST", contributors[1]
            ):
                entries.extend((player, chunk.date, metric, int(value))
                               for metric, value in zip(CLAIM_METRICS[:3], (pts, reb, ast), strict=True))
    return [
        {"subject": subject, "scope": scope, "metric": metric, "value": value, "source_ids": [chunk.chunk_id]}
        for subject, scope, metric, value in entries if subject and scope
    ]


def _same_field(claim: dict, fact: dict, *, include_scope: bool) -> bool:
    return (
        entity(claim["subject"]) == entity(fact["subject"])
        and claim["metric"] == fact["metric"]
        and (not include_scope or not claim["scope"] or normalized(claim["scope"]) == normalized(fact["scope"]))
    )


def score_answer(item: dict, claims: list[dict], refused: bool, evidence: list[EvidenceResult], status: str) -> dict:
    references = item["reference_facts"]
    proof = {row.chunk_id: source_claims(row) for row in evidence}
    matched = set()
    decisions = []
    for claim in claims:
        requested = [i for i, fact in enumerate(references) if _same_field(claim, fact, include_scope=False)]
        eligible = [i for i in requested if _same_field(claim, references[i], include_scope=True)]
        if not claim["scope"] and len(eligible) > 1:
            eligible = []
        correct = [
            i for i in eligible
            if same_value(claim["value"], references[i]["value"], references[i]["tolerance"])
        ]
        matched.update(correct)
        valid_sources = set()
        for chunk_id, facts in proof.items():
            if any(chunk_id in references[i]["supporting_chunk_ids"] for i in correct) or any(
                _same_field(claim, fact, include_scope=True) and same_value(claim["value"], fact["value"])
                for fact in facts
            ):
                valid_sources.add(chunk_id)
        cited = set(claim["source_ids"])
        decisions.append({
            **claim,
            "matched_reference": correct,
            "error": ("incorrect_requested_fact" if requested else "unverified_extra_claim")
            if (requested and not correct) or (not requested and not valid_sources) else None,
            "supporting_supplied_ids": sorted(valid_sources),
            "supported_cited_ids": sorted(valid_sources & cited),
            "unsupported_cited_ids": sorted(cited - valid_sources),
        })
    complete = len(matched) == len(references)
    accuracy = status == "ok" and not refused and complete and not any(claim["error"] for claim in decisions)
    return {
        "answer_accuracy": bool(accuracy) if item["answerable"] else None,
        "reference_facts_found": len(matched),
        "reference_facts_total": len(references),
        "cited_claims": sum(bool(row["source_ids"]) for row in decisions),
        "supported_cited_claims": sum(bool(row["supported_cited_ids"]) for row in decisions),
        "all_claims": len(decisions),
        "correct_refusal": bool(refused and status == "ok") if not item["answerable"] else None,
        "false_refusal": bool(refused and status == "ok") if item["answerable"] else None,
        "task_success": bool(accuracy if item["answerable"] else refused and status == "ok"),
        "claims": decisions,
    }
