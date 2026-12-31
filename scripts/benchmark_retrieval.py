"""Controlled pgvector ablation and a standalone TF-IDF control."""

from __future__ import annotations

import json
import platform
import subprocess
from collections import defaultdict
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .database import connect
from .eval_data import read_questions, sha256, snapshot
from .evaluate_retrieval import mrr, ndcg_at, recall_at
from .improved_retrieval import (
    database_filters,
    dense_candidates,
    load_chunks,
    psycopg2,
    rank_candidates,
    tfidf_candidates,
)
from .query_understanding import understand_query

CANDIDATE_LIMIT = 80
K = 10
SEED = 20260104
BOOTSTRAP_SAMPLES = 2000
DENSE_CONFIGS = {
    "dense": (False, False),
    "dense_filter": (True, False),
    "dense_rerank": (False, True),
    "dense_filter_rerank": (True, True),
}
SNAPSHOT_FIELDS = ("chunk_id", "chunk_type", "text", "player", "team", "opponent", "date", "season", "game_id", "source_type")


def preflight() -> dict:
    from .embeddings import DIMENSIONS, MODEL, embed_texts, model_digest

    digest = model_digest()
    expected = set(load_chunks().loc[:, list(SNAPSHOT_FIELDS)].itertuples(index=False, name=None))
    fields = ", ".join("date::text" if field == "date" else field for field in SNAPSHOT_FIELDS)
    with closing(connect(psycopg2)) as conn, conn, conn.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        extension = cur.fetchone()
        if not extension:
            raise RuntimeError("pgvector is missing from the selected evidence database.")
        cur.execute(
            f"SELECT {fields}, embedding_model, vector_dims(embedding), vector_norm(embedding) > 0 "
            "FROM nba_evidence_chunks"
        )
        indexed = set()
        invalid = 0
        for row in cur:
            indexed.add(row[:-3])
            invalid += row[-3:] != (digest, DIMENSIONS, True)
        cur.execute("SHOW server_version")
        postgres = cur.fetchone()[0]
    if indexed != expected:
        raise RuntimeError(
            f"DB snapshot differs from the CSV: {len(expected - indexed)} missing or changed, "
            f"{len(indexed - expected)} extra or changed. Use an isolated database."
        )
    if invalid:
        raise RuntimeError(f"{invalid} vectors are missing, invalid or tagged with a different model digest.")
    embed_texts(["NBA box score"])
    dense_candidates(embed_texts(["NBA points"])[0], understand_query("NBA points"), metadata=False, limit=1)
    return {
        "backend": "pgvector",
        "postgres": postgres,
        "pgvector": extension[0],
        "embedding_model": MODEL,
        "embedding_digest": digest,
        "ollama_client": version("ollama"),
        "indexed_chunks": len(indexed),
    }


def record(item: dict, name: str, candidates: list, ranked: list, filters: dict | None) -> dict:
    ids = list(dict.fromkeys(row.chunk_id for row in ranked))
    pool = list(dict.fromkeys(row.chunk_id for row in candidates))
    relevant = set(item["relevant_chunk_ids"])
    groups = [set(fact["supporting_chunk_ids"]) for fact in item["reference_facts"]]
    result = {
        "id": item["id"],
        "question": item["question"],
        "category": item["category"],
        "answerable": item["answerable"],
        "config": name,
        "backend": "tfidf" if name == "tfidf" else "pgvector",
        "filters": filters,
        "candidate_chunk_ids": pool,
        "retrieved_chunk_ids": ids,
    }
    if item["answerable"]:
        result.update({
            "recall@5": recall_at(ids, relevant, 5),
            "MRR@10": mrr(ids[:10], relevant),
            "nDCG@10": ndcg_at(ids, relevant, 10),
            "candidate_recall@80": recall_at(pool, relevant, CANDIDATE_LIMIT),
        })
        if item["category"] == "multi_evidence":
            result["all_fact_groups@5"] = all(set(ids[:5]) & group for group in groups)
    return result


def summarize(records: list[dict]) -> list[dict]:
    by_group = defaultdict(list)
    for row in records:
        if row["answerable"]:
            by_group[row["config"], "all"].append(row)
            by_group[row["config"], row["category"]].append(row)
    metrics = ("recall@5", "MRR@10", "nDCG@10", "candidate_recall@80", "all_fact_groups@5")
    summaries = []
    for (config, category), rows in by_group.items():
        summary = {"config": config, "category": category, "n": len(rows)}
        for metric in metrics:
            values = [row[metric] for row in rows if metric in row]
            if values:
                summary[metric] = mean(values)
                if metric == "all_fact_groups@5":
                    summary["n_multi_evidence"] = len(values)
        summaries.append(summary)
    return summaries


def paired_effects(records: list[dict]) -> dict:
    by_question = defaultdict(dict)
    for row in records:
        if row["answerable"] and row["config"] in DENSE_CONFIGS:
            by_question[row["id"]][row["config"]] = row["recall@5"]
    if not by_question:
        return {}
    dense, filtered, reranked, combined = (
        np.array([row[name] for row in by_question.values()]) for name in DENSE_CONFIGS
    )
    effects = {
        "filter_alone": filtered - dense,
        "rerank_alone": reranked - dense,
        "interaction": combined - filtered - reranked + dense,
        "rerank_with_filter": combined - filtered,
    }
    draws = np.random.default_rng(SEED).integers(0, len(dense), (BOOTSTRAP_SAMPLES, len(dense)))
    return {
        name: {
            "n": len(values),
            "delta_pp": float(values.mean() * 100),
            "ci95_pp": (np.percentile(values[draws].mean(axis=1), [2.5, 97.5]) * 100).tolist(),
        }
        for name, values in effects.items()
    }


def select_challenge(summaries: list[dict]) -> str:
    challengers = [
        row for row in summaries
        if row["category"] == "all" and row["config"] in DENSE_CONFIGS and row["config"] != "dense"
    ]
    return max(
        challengers,
        key=lambda row: (row["recall@5"], row["MRR@10"], -sum(DENSE_CONFIGS[row["config"]])),
    )["config"]


def run(
    eval_file: Path, output_dir: Path, challenge_from: Path | None, lexical_only: bool, smoke: bool
) -> None:
    started = perf_counter()
    questions = read_questions(eval_file)
    has_holdout = any("target_key" in item for item in questions)
    data_snapshot = snapshot()
    through = data_snapshot["box_scores"]["through"]
    if has_holdout and any(item["as_of_date"] != through for item in questions):
        raise ValueError(f"This retrieval benchmark uses the fixed snapshot as of {through}.")
    challenge = None
    if challenge_from:
        development = json.loads(challenge_from.read_text(encoding="utf-8"))
        if (
            development["split"] != "development"
            or development.get("smoke")
            or development["snapshot"] != data_snapshot
            or development["challenge"] not in DENSE_CONFIGS
        ):
            raise ValueError("The challenge selection must come from the full dev run against this snapshot.")
        challenge = development["challenge"]
    elif has_holdout and not lexical_only:
        raise ValueError("Pass --challenge-from with the full development summary before evaluating the holdout.")
    if smoke:
        questions = questions[:2]
    backend = {"backend": "tfidf"} if lexical_only else preflight()
    if not lexical_only:
        from .embeddings import embed_texts

    records = []
    for index, item in enumerate(questions, start=1):
        query = item["question"]
        lexical = tfidf_candidates(query, limit=CANDIDATE_LIMIT)
        records.append(record(item, "tfidf", lexical, lexical[:K], None))
        if not lexical_only:
            intent = understand_query(query)
            vector = embed_texts([query])[0]
            conditions, params = database_filters(intent)
            candidates = {
                filtered: dense_candidates(vector, intent, metadata=filtered, limit=CANDIDATE_LIMIT)
                for filtered in (False, True)
            }
            for name, (filtered, rerank) in DENSE_CONFIGS.items():
                pool = candidates[filtered]
                ranked = rank_candidates(pool, intent, k=K, rerank=rerank)
                filters = {"conditions": conditions, "parameters": params} if filtered else None
                records.append(record(item, name, pool, ranked, filters))
        if index % 10 == 0:
            print(f"Scored {index}/{len(questions)} queries.", flush=True)

    summaries = summarize(records)
    if not lexical_only and not has_holdout and not smoke:
        challenge = select_challenge(summaries)
    metadata = {
        "split": "holdout" if has_holdout else "development",
        "smoke": smoke,
        "n_questions": len(questions),
        "eval_file": str(eval_file),
        "eval_sha256": sha256(eval_file),
        "snapshot": data_snapshot,
        "backend": backend,
        "base_revision": "6822dce",
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "hardware": platform.platform(),
        "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn")},
        "seed": SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "candidate_limit": CANDIDATE_LIMIT,
        "k": K,
        "challenge": challenge,
        "challenge_source_sha256": sha256(challenge_from) if challenge_from else None,
        "metrics": summaries,
        "paired_effects": paired_effects(records),
        "run_seconds": round(perf_counter() - started, 3),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "retrieval.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for row in summaries:
        if row["category"] == "all":
            print(f"{row['config']}: n={row['n']}, recall@5={row['recall@5']:.3f}, MRR@10={row['MRR@10']:.3f}")
    print(f"Wrote {len(records)} query/config records to {output_dir}.")
