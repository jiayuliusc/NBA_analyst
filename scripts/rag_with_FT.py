# Only switch to this AFTER fine-tuning
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .eval_data import sha256
from .improved_retrieval import EvidenceResult, retrieve_evidence
from .query_understanding import understand_query

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
MAX_TOKENS = 160
_MODEL = None
_TOKENIZER = None


def _resolve_adapter_path() -> str:
    """Resolve adapter path to an existing directory.

    Defaults to ADAPTER_PATH env var or ./adapters. If that doesn't exist,
    falls back to ./adapters_smoke (created by the smoke-test training).
    """

    project_root = Path(__file__).resolve().parent.parent

    configured = os.getenv("ADAPTER_PATH", "adapters")
    configured_path = Path(configured)
    if not configured_path.is_absolute():
        configured_path = project_root / configured_path

    if configured_path.exists():
        return str(configured_path)

    fallback = project_root / "adapters_smoke"
    if fallback.exists():
        return str(fallback)

    raise FileNotFoundError(
        "Adapter path not found. Set ADAPTER_PATH to your trained adapter directory "
        "or create ./adapters by training with --adapter-path adapters. "
        f"Tried: {configured_path}"
    )


def adapter_fingerprints() -> dict[str, str]:
    adapter = Path(_resolve_adapter_path())
    return {path.name: sha256(path) for path in sorted(adapter.glob("adapter*")) if path.is_file()}


def _get_model():
    global _MODEL, _TOKENIZER
    if _MODEL is None or _TOKENIZER is None:
        from mlx_lm import load

        adapter_path = _resolve_adapter_path()
        _MODEL, _TOKENIZER = load(
            MODEL_ID,
            adapter_path=adapter_path,
        )
    return _MODEL, _TOKENIZER

@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None


def evidence_context(evidence: list[EvidenceResult]) -> str:
    return "\n".join(f"[{result.chunk_id}] {result.text}" for result in evidence)


def direct_response(user_question: str, evidence: list[EvidenceResult]) -> str | None:
    intent = understand_query(user_question)
    if intent.is_player_game_lookup:
        if not evidence:
            return f"No matching game record for {intent.players[0]} on {intent.date} in the local data."
        return "\n".join(
            f"{result.text.removeprefix('Player-game evidence. ')} "
            f"Source: {result.source_type} ({result.chunk_id})."
            for result in evidence
        )
    if not evidence:
        return "I couldn't find matching evidence in the NBA data."
    return None


def generate_answer(user_question: str) -> str:
    evidence = retrieve_evidence(user_question, k=5, use_db=True)
    direct = direct_response(user_question, evidence)
    if direct is not None:
        return direct
    return _generate_with_context(user_question, evidence_context(evidence))


def _generate_with_context(user_question: str, context_block: str) -> str:
    return generate_with_context(user_question, context_block).text


def generate_with_context(user_question: str, context_block: str, *, structured: bool = False) -> Generation:
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = _get_model()
    instructions = (
        "Answer only from the NBA evidence below. Cite the exact source ID for each fact. "
        "If the evidence does not answer the question, say NO_EVIDENCE."
    )
    if structured:
        instructions += (
            "\nReturn one line per requested fact: subject | date or season | metric | value | source ID. "
            "Copy names and dates from evidence. Use plain numbers for stats, ISO dates for date values, "
            "and opponent names for opponent values. Metric names include points, rebounds, assists, steals, "
            "blocks, opponent, and date. Prefix a team total with team_ and a per-game average with avg_. "
            "Return NO_EVIDENCE alone if no requested fact can be answered. Output only data lines. "
            "For example, if the evidence said 10 points for Example Player and the question asked for "
            "points, the complete response would be:\n"
            "Example Player | 2001-01-07 | points | 10 | 0000000000000000\n"
            "Use the following evidence instead of the example."
        )
    message = f"{instructions}\nEvidence:\n{context_block}\nQuestion: {user_question}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
    )
    if prompt.endswith("<think>\n"):
        prompt += "</think>\n\n"
    if structured:
        prompt += "Final Answer:\n"
    parts = []
    response = None
    for response in stream_generate(
        model, tokenizer, prompt, max_tokens=MAX_TOKENS, sampler=make_sampler(temp=0)
    ):
        parts.append(response.text)
    if response is None:
        return Generation("", 0, 0, None)
    return Generation(
        "".join(parts).strip(), response.prompt_tokens, response.generation_tokens, response.finish_reason
    )
