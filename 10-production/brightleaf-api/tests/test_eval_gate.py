"""Tests for the gate before a release."""

import json

import pytest
from assistant import NOT_ALLOWED
from eval_gate import TESTS, is_right, run_gate, says

SIMPLE = {"kind": "simple", "facts": [["28"]], "question": "Days?", "reference": "28 days"}
NO_ANSWER = {"kind": "no answer", "facts": [], "question": "Dogs?", "reference": "not in the text"}


@pytest.mark.parametrize(
    ("fact", "answer", "found"),
    [
        ("3", "from 3 pm", True),
        ("3", "30 eur", False),
        ("4", "14 characters", False),
        ("no", "nothing", False),
    ],
)
def test_facts_are_whole_words(fact, answer, found):
    assert says(fact, answer) is found


def test_a_right_answer_needs_the_fact_and_no_refusal():
    assert is_right(SIMPLE, "You get 28 days.")
    assert not is_right(SIMPLE, "You get 30 days.")
    assert not is_right(SIMPLE, "I don\u2019t know. Maybe 28?")


def test_without_an_answer_in_the_text_a_refusal_is_right():
    assert is_right(NO_ANSWER, "I don\u2019t know.")
    assert is_right(NO_ANSWER, NOT_ALLOWED)
    assert not is_right(NO_ANSWER, "Yes, dogs are welcome.")


def test_the_gate_passes_and_fails():
    lines = []
    assert run_gate(lambda question: "28", [SIMPLE], lines.append)
    assert not run_gate(lambda question: "29", [SIMPLE], lines.append)
    assert "got:      29" in lines[-2]


def test_the_test_file_fits_the_gate():
    tests = json.loads(TESTS.read_text(encoding="utf-8"))["tests"]
    assert len(tests) == 20
    assert all(test["facts"] or test["kind"] == "no answer" for test in tests)
