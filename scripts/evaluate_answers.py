"""Run fixed-model answer, citation and latency evaluation on the NBA holdout."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from collections import Counter
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .answer_scoring import parse_generation, score_answer, source_claims
from .benchmark_retrieval import CANDIDATE_LIMIT, DENSE_CONFIGS, preflight
from .embeddings import embed_texts
from .eval_data import read_questions, sha256, snapshot
from .improved_retrieval import EvidenceResult, dense_candidates, load_chunks, rank_candidates, retrieve_evidence
from .query_understanding import understand_query
from .rag_with_FT import (
    MAX_TOKENS,
    MODEL_ID,
    _resolve_adapter_path,
    direct_response,
    evidence_context,
    generate_with_context,
)


def _ms(start: float) -> float:
    return round((perf_counter() - start) * 1000, 3)


def retrieve(item: dict, name: str, k: int) -> tuple[list[EvidenceResult], dict]:
    query = item["question"]
    if name == "product":
        details = {}
        return retrieve_evidence(query, k=k, use_db=True, trace=details), details
    filtered, rerank = DENSE_CONFIGS[name]
    intent = understand_query(query)
    candidates = dense_candidates(embed_texts([query])[0], intent, metadata=filtered, limit=CANDIDATE_LIMIT)
    return rank_candidates(candidates, intent, k=k, rerank=rerank), {"backend": "pgvector"}


def answer(
    item: dict, evidence: list[EvidenceResult], lane: str, model_error: str | None, *,
    trace: dict, retrieval_ms: float | None, match_recorded_ranks: bool | None = None,
) -> dict:
    query = item["question"]
    start = perf_counter()
    context = evidence_context(evidence)
    raw = direct_response(query, evidence) if lane == "product" else None
    status, reason, parsed_errors = "ok", None, []
    claims, refused = [], False
    model_called = False
    input_tokens, output_tokens = 0, 0
    finish_reason = None
    if raw is not None or not evidence:
        refused = not evidence
        if raw is None:
            raw = "NO_EVIDENCE"
        if evidence and lane == "product":
            claims = [claim for chunk in evidence for claim in source_claims(chunk)]
    elif model_error:
        status, reason = "model_unavailable", model_error
        input_tokens, output_tokens = None, None
    else:
        model_called = True
        input_tokens, output_tokens = None, None
        try:
            generated = generate_with_context(query, context, structured=True)
        except TimeoutError as exc:
            status, reason = "timeout", str(exc)
        except Exception as exc:
            status, reason = "generation_error", f"{type(exc).__name__}: {exc}"
        else:
            raw = generated.text
            input_tokens, output_tokens = generated.prompt_tokens, generated.completion_tokens
            finish_reason = generated.finish_reason
            claims, refused, parsed_errors = parse_generation(raw)
            if finish_reason == "length":
                status = "truncated"
            elif parsed_errors:
                status = "format_error"

    downstream_ms = _ms(start)
    return {
        "id": item["id"], "question": query, "category": item["category"], "answerable": item["answerable"],
        "lane": lane, "retrieval": trace, "retrieval_ms": retrieval_ms,
        "end_to_end_ms": round(retrieval_ms + downstream_ms, 3) if retrieval_ms is not None else None,
        "same_ranked_ids_as_quality_run": match_recorded_ranks,
        "model_called": model_called, "prompt_tokens": input_tokens, "completion_tokens": output_tokens,
        "status": status, "error": reason, "finish_reason": finish_reason, "format_errors": parsed_errors,
        "evidence_chunk_ids": [row.chunk_id for row in evidence], "context": context,
        "raw_response": raw, "refused": refused,
        **score_answer(item, claims, refused, evidence, status),
    }


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    p50, p95 = np.percentile(values, [50, 95]).tolist()
    return {"n": len(values), "p50": round(p50, 3), "p95": round(p95, 3)}


def summarize(rows: list[dict]) -> dict:
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    def proportion(key):
        values = [row[key] for row in rows if row[key] is not None]
        return {"n": len(values), "rate": ratio(sum(values), len(values))}

    def share(numerator, denominator):
        count = sum(row[denominator] for row in rows)
        return {"n": count, "rate": ratio(sum(row[numerator] for row in rows), count)}

    return {
        "n": len(rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "backend_counts": dict(Counter(row["retrieval"]["backend"] for row in rows)),
        "answer_accuracy": proportion("answer_accuracy"),
        "fact_coverage": share("reference_facts_found", "reference_facts_total"),
        "citation_faithfulness": share("supported_cited_claims", "cited_claims"),
        "correct_citation_coverage": share("supported_cited_claims", "all_claims"),
        "correct_refusal": proportion("correct_refusal"),
        "false_refusal": proportion("false_refusal"),
        "task_success": proportion("task_success"),
        "retrieval_ms": _percentiles([row["retrieval_ms"] for row in rows if row["retrieval_ms"] is not None]),
        "end_to_end_ms": _percentiles([row["end_to_end_ms"] for row in rows if row["end_to_end_ms"] is not None]),
        "model_calls": sum(row["model_called"] for row in rows),
        "changed_rankings": sum(row["same_ranked_ids_as_quality_run"] is False for row in rows),
        **{
            key: {"n": len(values), "mean": round(mean(values), 2) if values else None}
            for key in ("prompt_tokens", "completion_tokens")
            for values in ([row[key] for row in rows if row[key] is not None],)
        },
    }


def gold_reruns(items: list[dict], answers: list[dict], quality_rows: dict, config: str, model_error: str | None) -> list[dict]:
    by_id = {item["id"]: item for item in items}
    choices = []
    categories = set()
    diagnosis_types = set()
    for row in answers:
        if row["lane"] != "challenge_top5" or row["answer_accuracy"] is not False:
            continue
        item = by_id[row["id"]]
        original = quality_rows[item["id"], config]
        groups = [set(fact["supporting_chunk_ids"]) for fact in item["reference_facts"]]
        if not all(set(original["candidate_chunk_ids"]) & group for group in groups):
            filter_applied = DENSE_CONFIGS[config][0]
            unfiltered = quality_rows[item["id"], "dense"]["candidate_chunk_ids"]
            diagnosis = "metadata_filter_removed_fact" if (
                filter_applied and all(set(unfiltered) & group for group in groups)
            ) else "candidate_pool_incomplete"
        elif not all(set(row["evidence_chunk_ids"]) & group for group in groups):
            diagnosis = "top5_ranking_incomplete"
        else:
            diagnosis = "generation_with_sufficient_evidence"
        choices.append((item, diagnosis))
    chunks = load_chunks().set_index("chunk_id", drop=False)
    selected = []
    while choices and len(selected) < 3:
        index = next(
            (i for i, (item, diagnosis) in enumerate(choices)
             if diagnosis not in diagnosis_types and item["category"] not in categories),
            next((i for i, (item, _) in enumerate(choices) if item["category"] not in categories), 0),
        )
        item, diagnosis = choices.pop(index)
        categories.add(item["category"])
        diagnosis_types.add(diagnosis)
        gold_ids = list(dict.fromkeys(fact["supporting_chunk_ids"][0] for fact in item["reference_facts"]))
        evidence = []
        for chunk_id in gold_ids:
            chunk = chunks.loc[chunk_id]
            kwargs = {field.name: chunk[field.name] for field in fields(EvidenceResult) if field.name in chunk}
            evidence.append(EvidenceResult(**kwargs, score=1.0))
        result = answer(item, evidence, "gold_evidence", model_error, trace={"backend": "gold"}, retrieval_ms=None)
        selected.append({**result, "original_diagnosis": diagnosis})
    return selected


def run(eval_file: Path, retrieval_results: Path, output_dir: Path, smoke: bool) -> None:
    started = perf_counter()
    items = read_questions(eval_file)
    quality_path = retrieval_results / "summary.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    if (
        quality["eval_sha256"] != sha256(eval_file)
        or quality["snapshot"] != snapshot()
        or quality["split"] != "holdout"
        or quality["smoke"]
        or quality["challenge"] not in DENSE_CONFIGS
    ):
        raise ValueError("Use the matching full holdout retrieval run with the preselected dense challenge.")
    quality_rows = {}
    with (retrieval_results / "retrieval.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            quality_rows[row["id"], row["config"]] = row
    if smoke:
        items = items[:2]
    backend = preflight()
    if backend["embedding_digest"] != quality["backend"]["embedding_digest"]:
        raise RuntimeError("The serving local embedding model differs from the recorded retrieval run.")
    challenge = quality["challenge"]
    lanes = {"dense_top5": ("dense", 5), "challenge_top5": (challenge, 5), "challenge_top3": (challenge, 3), "product": ("product", 5)}
    model_error = None
    cold_start = perf_counter()
    adapter_hashes = {}
    model_version = version("mlx-lm") if _has_mlx() else None
    try:
        adapter = _resolve_adapter_path()
        adapter_hashes = {path.name: sha256(path) for path in sorted(adapter.glob("adapter*")) if path.is_file()}
        generate_with_context("How many points did Example Player score?",
                              "[0000000000000000] Example Player scored 1 point.", structured=True)
    except Exception as exc:
        model_error = f"{type(exc).__name__}: {exc}"
        print(f"Model warm-up failed: {model_error}", flush=True)
    cold_ms = _ms(cold_start)

    output_dir.mkdir(parents=True, exist_ok=True)
    provisional = output_dir / "answers.inprogress.jsonl"
    answers = []
    with provisional.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(items, start=1):
            for lane, (config, k) in lanes.items():
                start = perf_counter()
                evidence, trace = retrieve(item, config, k)
                runtime = _ms(start)
                expected = None
                if config != "product":
                    recorded_ids = quality_rows[item["id"], config]["retrieved_chunk_ids"][:k]
                    expected = recorded_ids == [row.chunk_id for row in evidence]
                row = answer(item, evidence, lane, model_error, trace=trace, retrieval_ms=runtime,
                             match_recorded_ranks=expected)
                answers.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            print(f"Ran answers for {index}/{len(items)} questions.", flush=True)
    provisional.replace(output_dir / "answers.jsonl")
    gold = [] if smoke else gold_reruns(items, answers, quality_rows, challenge, model_error)
    (output_dir / "gold_evidence.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in gold),
                                                    encoding="utf-8")
    metadata = {
        "n_questions": len(items), "smoke": smoke, "eval_sha256": sha256(eval_file),
        "retrieval_summary_sha256": sha256(quality_path),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "hardware": platform.platform(), "backend": backend, "challenge": challenge,
        "model": MODEL_ID, "mlx_lm": model_version, "adapter_files_sha256": adapter_hashes,
        "temperature": 0, "max_completion_tokens": MAX_TOKENS,
        "count_source": "MLX stream_generate; 0 for direct/no-context routes, null for unavailable calls",
        "cold_model_load_plus_warmup_ms": cold_ms, "model_warmup_error": model_error,
        "request_conditions": "Warm sequential queries; live Ollama embed, DB recall and MLX generation without results cache.",
        "lanes": {lane: summarize([row for row in answers if row["lane"] == lane]) for lane in lanes},
        "gold_reruns": len(gold), "run_seconds": round(perf_counter() - started, 3),
    }
    (output_dir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(answers)} answer measurements and {len(gold)} gold-evidence checks to {output_dir}.")


def _has_mlx() -> bool:
    from importlib.metadata import PackageNotFoundError

    try:
        version("mlx-lm")
    except PackageNotFoundError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--retrieval-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        run(args.eval_file, args.retrieval_results, args.output_dir, args.smoke)
    except Exception as exc:
        parser.exit(1, f"Answer evaluation failed: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
