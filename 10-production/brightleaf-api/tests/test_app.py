"""Tests for the web service: input, answers, streams, errors, and the line."""

import json

import app as service
import httpx
import ollama
import pytest
from fakes import FakeModel, make_assistant
from fastapi.testclient import TestClient

QUESTION = {"text": "How many vacation days do I get?"}


@pytest.fixture
def client_for(tmp_path):
    """Return a function that starts the service with a fake model."""
    clients = []

    def start(*replies) -> TestClient:
        """One running service."""
        assistant = make_assistant(tmp_path, FakeModel(*replies))
        client = TestClient(service.create_app(lambda: assistant))
        client.__enter__()  # runs the start of the service
        clients.append(client)
        return client

    yield start
    for client in clients:
        client.__exit__(None, None, None)


def events(response) -> list[tuple[str, object]]:
    """The events of a stream as (name, data) pairs."""
    found, name = [], ""
    for line in response.text.splitlines():
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            found.append((name, json.loads(line.removeprefix("data: "))))
    return found


def test_health(client_for):
    assert client_for().get("/health").json() == {"status": "ok"}


def test_ask(client_for):
    body = client_for("You get 28 days.").post("/ask", json=QUESTION).json()
    assert body["answer"] == "You get 28 days."
    assert body["sources"] == ["handbook.md: 3. Vacation"]


@pytest.mark.parametrize("text", ["", "ab", "x" * 1001])
def test_a_question_that_is_too_short_or_too_long_is_refused(client_for, text):
    assert client_for().post("/ask", json={"text": text}).status_code == 422


def test_the_stream_sends_pieces_and_then_the_checked_answer(client_for):
    found = events(client_for("You get 28 days.").post("/ask/stream", json=QUESTION))
    assert [name for name, _ in found] == ["token"] * 4 + ["done"]
    assert found[-1][1]["answer"] == "You get 28 days."


def test_the_stream_replaces_an_answer_that_fails_the_checks(client_for):
    found = events(client_for("You get 32 days.").post("/ask/stream", json=QUESTION))
    assert found[-1][1]["step"] == "output checks"


@pytest.mark.parametrize(
    ("error", "status", "words"),
    [
        (ollama.ResponseError('model "x" not found', 404), 503, "not downloaded"),
        (httpx.ReadTimeout("slow"), 504, "too long"),
    ],
)
def test_a_problem_with_the_model_gives_a_clear_message(client_for, error, status, words):
    response = client_for(error).post("/ask", json=QUESTION)
    assert response.status_code == status
    assert words in response.json()["detail"]


def test_a_problem_in_a_stream_ends_it_with_an_error_event(client_for):
    found = events(client_for(httpx.ReadTimeout("slow")).post("/ask/stream", json=QUESTION))
    assert found == [("error", service.TOO_SLOW)]


def test_a_full_line_is_refused_and_every_place_is_given_back(client_for, monkeypatch):
    monkeypatch.setattr(service, "MAX_WAITING", 0)
    response = client_for("You get 28 days.").post("/ask", json=QUESTION)
    assert (response.status_code, response.headers["Retry-After"]) == (503, "10")

    monkeypatch.setattr(service, "MAX_WAITING", 1)
    client = client_for("You get 28 days.")
    codes = [client.post(path, json=QUESTION).status_code for path in ("/ask", "/ask/stream") * 3]
    assert codes == [200] * 6


def test_feedback_lands_in_the_trace_file(client_for, tmp_path):
    response = client_for().post("/feedback", json={"id": "abc", "good": False, "note": "wrong"})
    assert response.status_code == 204
    line = json.loads((tmp_path / "traces.jsonl").read_text(encoding="utf-8"))
    assert (line["step"], line["id"], line["good"]) == ("feedback", "abc", False)
