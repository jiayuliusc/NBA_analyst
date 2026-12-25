"""Answer a single-game question using verified box-score evidence."""
from __future__ import annotations

import json
import os
import re
from contextlib import closing
from http.client import HTTPException, HTTPSConnection

from .postgame_report import format_box_score, validate_game_date


DEFAULT_MODEL = "liquid/lfm-3-1.7b:free"
FREE_MODEL = re.compile(r"[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*:free")
REQUEST_TIMEOUT = 12
MAX_RESPONSE_BYTES = 64 * 1024
MAX_ANSWER_CHARS = 1000
MAX_QUESTION_CHARS = 240
QUESTION_HELP = (
    "Ask about one player's latest game or use a date in YYYY-MM-DD format. "
    "For example: How did Stephen Curry play in his last game?"
)
QUESTION = re.compile(
    r"(?:how did (?P<performance>.+?) (?:play|do)"
    r"|how many (?:points|rebounds|assists|steals|blocks) did "
    r"(?P<stat>.+?) (?:have|record|score|get)"
    r"|(?:what (?:was|were)|show me) (?P<box_score>.+?)['’]s (?:stats|box score))"
    r" (?:on (?P<date>\d{4}-\d{2}-\d{2})"
    r"|(?:in|from) (?:(?:his|their|the) )?(?:last|latest|most recent) game)[?.]?",
    re.IGNORECASE,
)


class AnswerUnavailable(RuntimeError):
    """An expected provider failure with a message safe to display."""


def parse_question(question: str) -> tuple[str, str]:
    if len(question) > MAX_QUESTION_CHARS or not question.isprintable():
        raise ValueError(QUESTION_HELP)
    match = QUESTION.fullmatch(question)
    if match is None:
        raise ValueError(QUESTION_HELP)
    player = match["performance"] or match["stat"] or match["box_score"]
    date = match["date"] or "latest"
    validate_game_date(date)
    return player, date


def generate_answer(question: str, evidence: str) -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise AnswerUnavailable("AI answers are unavailable until the site configures OpenRouter.")
    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL).strip()
    if not FREE_MODEL.fullmatch(model):
        raise AnswerUnavailable("AI answers are unavailable because no free model is configured.")

    payload = {
        "model": model,
        "provider": {"max_price": {"prompt": 0, "completion": 0, "request": 0}},
        "stream": False,
        "temperature": 0,
        "max_tokens": 768,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer the NBA question in one or two short sentences using only the "
                    "provided verified box score. The site already resolved the game, "
                    "including for latest-game questions. Use the exact figures and game facts from "
                    "that evidence. If the evidence does not answer the question, say so. "
                    "Return plain text. The site supplies the citation separately."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nVerified box score: {evidence}",
            },
        ],
    }
    if model == DEFAULT_MODEL:
        payload["reasoning"] = {"max_tokens": 192, "exclude": True}

    try:
        with closing(HTTPSConnection("openrouter.ai", timeout=REQUEST_TIMEOUT)) as connection:
            connection.request(
                "POST", "/api/v1/chat/completions", body=json.dumps(payload).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with connection.getresponse() as response:
                if response.status == 429:
                    raise AnswerUnavailable("The free AI model is rate limited. Try again later.")
                if response.status != 200:
                    raise AnswerUnavailable("The free AI model is temporarily unavailable.")
                body = response.read(MAX_RESPONSE_BYTES + 1)
    except TimeoutError:
        raise AnswerUnavailable("The free AI model timed out. Try again later.") from None
    except (OSError, HTTPException, ValueError):
        raise AnswerUnavailable("The free AI model is temporarily unavailable.") from None

    try:
        if len(body) > MAX_RESPONSE_BYTES:
            raise ValueError
        choice = json.loads(body)["choices"][0]
        answer = choice["message"]["content"]
        if choice["finish_reason"] == "length":
            raise AnswerUnavailable("The free AI model did not finish its answer. Try again later.")
        if choice["finish_reason"] != "stop" or not isinstance(answer, str):
            raise ValueError
        answer = " ".join(answer.split())
        if not 0 < len(answer) <= MAX_ANSWER_CHARS or not answer.isprintable():
            raise ValueError
    except (KeyError, IndexError, TypeError, ValueError):
        raise AnswerUnavailable("The free AI model returned an unusable answer.") from None
    return answer


def format_answer(question: str, evidence: dict) -> str:
    try:
        summary = f"AI answer\n\n{generate_answer(question, evidence['text'])}"
    except AnswerUnavailable as error:
        summary = f"{error} The verified box score is below."
    return f"{summary}\n\n{format_box_score(evidence)}"
