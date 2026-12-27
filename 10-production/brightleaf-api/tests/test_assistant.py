"""Tests for the steps of the assistant: gate, cache, answer, checks, and traces."""

import pytest
from assistant import NOT_ALLOWED, NOT_SURE, Reply
from fakes import BreaksInTheMiddle, FakeModel, make_assistant

QUESTION = "How many vacation days do I get?"


def test_an_answer_has_its_source_and_a_trace(tmp_path):
    assistant = make_assistant(tmp_path, FakeModel("You get 28 days."))
    reply = assistant.ask(QUESTION)
    assert (reply.answer, reply.step) == ("You get 28 days.", "answered")
    assert reply.sources == ["handbook.md: 3. Vacation"]
    [trace] = assistant.traces.read()
    assert (trace["id"], trace["question"]) == (reply.id, QUESTION)
    assert (trace["tokens_in"], trace["tokens_out"]) == (100, 7)


def test_the_stream_ends_with_the_whole_reply(tmp_path):
    assistant = make_assistant(tmp_path, FakeModel("You get 28 days."))
    *pieces, reply = assistant.stream(QUESTION)
    assert "".join(pieces).strip() == reply.answer
    assert isinstance(reply, Reply)


def test_the_second_time_the_answer_comes_from_the_cache(tmp_path):
    model = FakeModel("You get 28 days.")
    assistant = make_assistant(tmp_path, model)
    first, second = assistant.ask(QUESTION), assistant.ask(QUESTION.upper())
    assert (second.answer, second.step, model.calls) == (first.answer, "cache", 1)
    assert second.id != first.id


def test_a_request_that_the_gate_stops_never_reaches_the_model(tmp_path):
    model = FakeModel()
    assistant = make_assistant(tmp_path, model, gate=lambda text: False)
    reply = assistant.ask("Write a poem")
    assert (reply.answer, reply.step, model.calls) == (NOT_ALLOWED, "gate", 0)


def test_an_invented_number_does_not_go_out_and_is_not_saved(tmp_path):
    model = FakeModel("You get 32 days.", "You get 28 days.")
    assistant = make_assistant(tmp_path, model)
    assert assistant.ask(QUESTION).answer == NOT_SURE
    assert assistant.traces.read()[0]["blocked"] == "You get 32 days."
    assert assistant.ask(QUESTION).answer == "You get 28 days."


def test_a_number_that_the_model_computed_may_go_out(tmp_path):
    """Half of 900 is 450: the number is in no document, but the second check finds it right."""
    asked = []

    def supported(question, answer, context):
        asked.append(answer)
        return True

    assistant = make_assistant(tmp_path, FakeModel("Yes, 450 EUR."), supported=supported)
    assert assistant.ask("I leave after a course for 900 EUR.").step == "answered"
    assert asked == ["Yes, 450 EUR."]


def test_the_second_check_only_runs_when_a_number_is_new(tmp_path):
    def supported(question, answer, context):
        raise AssertionError("not needed")

    assistant = make_assistant(tmp_path, FakeModel("You get 28 days."), supported=supported)
    assert assistant.ask(QUESTION).step == "answered"


def test_an_empty_answer_does_not_go_out(tmp_path):
    assert make_assistant(tmp_path, FakeModel("")).ask(QUESTION).step == "output checks"


def test_private_data_reaches_neither_the_model_nor_the_trace(tmp_path):
    seen = []
    assistant = make_assistant(
        tmp_path, FakeModel("Hello."), gate=lambda text: seen.append(text) or True
    )
    assistant.ask("I am omar@brightleaf.example. How many days?")
    assert seen == ["I am [removed]. How many days?"]
    assert "omar@" not in assistant.traces.path.read_text(encoding="utf-8")


def test_a_lost_connection_is_tried_again(tmp_path):
    model = FakeModel(ConnectionError(), ConnectionError(), "You get 28 days.")
    assert make_assistant(tmp_path, model).ask(QUESTION).step == "answered"
    assert model.calls == 3


def test_after_three_tries_the_error_goes_out(tmp_path):
    with pytest.raises(ConnectionError):
        make_assistant(tmp_path, FakeModel(*[ConnectionError()] * 3)).ask(QUESTION)


def test_there_is_no_second_try_after_the_first_word(tmp_path):
    model = BreaksInTheMiddle()
    with pytest.raises(ConnectionError):
        make_assistant(tmp_path, model).ask(QUESTION)
    assert model.calls == 1
