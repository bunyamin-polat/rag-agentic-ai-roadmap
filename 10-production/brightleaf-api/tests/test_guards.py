"""Tests for the checks around the model."""

import pytest
from guards import Decision, answer_problems, make_gate, numbers, remove_private_data
from langchain_core.exceptions import OutputParserException

CONTEXT = "Full-time employees get 28 vacation days. Core hours are 10:00 to 15:00."


def test_private_data_is_removed():
    text = "I am BL-20417, omar@brightleaf.example, card 4111 1111 1111 1111."
    assert remove_private_data(text) == "I am [removed], [removed], card [removed]."


@pytest.mark.parametrize(
    "text", ["How many vacation days do I get?", "I paid 1,250 EUR on 12 March 2026.", "Room 4.12"]
)
def test_normal_numbers_stay(text):
    assert remove_private_data(text) == text


def test_numbers_reads_times_and_thousands():
    assert numbers("from 10:00, up to 1,500 EUR") == {"10", "00", "1500"}


def test_a_number_from_the_context_or_the_question_is_fine():
    assert answer_problems("Can I take 30 days?", "No, you get 28 days, not 30.", CONTEXT) == []


def test_an_invented_number_is_a_problem():
    problems = answer_problems("How many days?", "You get 32 days.", CONTEXT)
    assert problems == ["numbers without a source: 32"]


def test_a_very_long_answer_is_a_problem():
    assert answer_problems("Why?", "word " * 201, CONTEXT) == ["too long"]


def test_the_gate_returns_the_decision_of_the_model():
    class Model:
        """Remembers the prompt and always says no."""

        def with_structured_output(self, form):
            assert form is Decision
            return self

        def invoke(self, prompt):
            self.prompt = prompt
            return {"reason": "off topic", "allowed": False}

    model = Model()
    assert make_gate(model)("Write a poem") is False
    assert model.prompt.endswith("Request:\nWrite a poem")


def test_a_gate_without_a_clear_decision_says_no():
    class Model:
        """A model that does not fill the form."""

        def with_structured_output(self, form):
            return self

        def invoke(self, prompt):
            raise OutputParserException("no JSON")

    assert make_gate(Model())("How many days?") is False
