"""The gate before a new version goes live: ask 20 questions, and say yes or no.

Run it from the repo root. It ends with the exit code 1 if too many answers are wrong, so a
script can stop the release:

    uv run python 10-production/brightleaf-api/eval_gate.py
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

from assistant import NOT_ALLOWED

TESTS = Path(__file__).parent.parent / "data" / "answer_tests.json"
MIN_SHARE = 0.85  # below the share of right answers in our own runs, with a little room
REFUSALS = ("don't know", "do not know", "does not say", "not specified", "not mentioned")


def says(fact: str, answer: str) -> bool:
    """True if the fact stands in the answer as a whole word, so "3" is not found in "30"."""
    return re.search(rf"(?<![\w.]){re.escape(fact.lower())}(?!\w)", answer) is not None


def is_right(test: dict, answer: str) -> bool:
    """Check one answer with code: every needed fact, or an honest "I don't know"."""
    answer = answer.lower()
    for fancy, plain in (("\u2019", "'"), ("\u202f", " "), ("\u2011", "-")):
        answer = answer.replace(fancy, plain)
    refused = any(phrase in answer for phrase in (*REFUSALS, NOT_ALLOWED.lower()))
    if test["kind"] == "no answer":
        return refused
    return not refused and all(any(says(word, answer) for word in group) for group in test["facts"])


def run_gate(ask: Callable[[str], str], tests: list[dict], show: Callable = print) -> bool:
    """Ask every question. Returns True if enough answers are right."""
    right = 0
    for test in tests:
        answer = ask(test["question"])
        if is_right(test, answer):
            right += 1
        else:
            show(f"WRONG  {test['question']}")
            show(f"       expected: {test['reference']}")
            show(f"       got:      {' '.join(answer.split())[:160]}")
    share = right / len(tests)
    passed = share >= MIN_SHARE
    verdict = "PASSED" if passed else "FAILED"
    show(f"{verdict}: {right} of {len(tests)} right ({share:.0%}), needed {MIN_SHARE:.0%}")
    return passed


if __name__ == "__main__":
    from assistant import build_assistant

    assistant = build_assistant(traces=Path(__file__).parent / ".cache" / "eval_traces.jsonl")
    cases = json.loads(TESTS.read_text(encoding="utf-8"))["tests"]
    sys.exit(0 if run_gate(lambda question: assistant.ask(question).answer, cases) else 1)
