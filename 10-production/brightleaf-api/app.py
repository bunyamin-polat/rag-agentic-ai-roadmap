"""The web service: questions come in over HTTP, and checked answers go out.

Run it from the repo root, then open http://127.0.0.1:7873/docs to try it:

    uv run python 10-production/brightleaf-api/app.py
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from threading import BoundedSemaphore

import httpx
import uvicorn
from assistant import Assistant, Reply, build_assistant
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from roadmap import OLLAMA_ERRORS, explain_ollama_error

MAX_WAITING = 8  # with more requests at once, the last one would wait for minutes
TOO_SLOW = "The model needs too long. Please try again."
TOO_MANY = "Many people are asking right now. Please try again in a moment."
MODEL_ERRORS = (*OLLAMA_ERRORS, httpx.TimeoutException)


class Question(BaseModel):
    """What a client sends."""

    text: str = Field(min_length=3, max_length=1000, examples=["How many vacation days do I get?"])


class Answer(BaseModel):
    """What a client gets back."""

    id: str = Field(description="the id of the request, for feedback and for the trace file")
    answer: str
    sources: list[str]
    step: str = Field(description="the step that decided: answered, cache, gate, or output checks")
    seconds: float


class Feedback(BaseModel):
    """A user says whether an answer was good."""

    id: str = Field(min_length=1, max_length=40)
    good: bool
    note: str = Field(default="", max_length=500)


def explain(error: Exception) -> tuple[int, str]:
    """The status code and the message for a problem with the model."""
    if isinstance(error, httpx.TimeoutException):
        return 504, TOO_SLOW
    return 503, explain_ollama_error(error)


def create_app(build: Callable[[], Assistant] = build_assistant) -> FastAPI:
    """The service. `build` makes the assistant when the service starts."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build the assistant before the first request."""
        app.state.assistant = build()
        yield

    api = FastAPI(
        title="Brightleaf API",
        description="Answers questions about working at Brightleaf, a made-up company.",
        lifespan=lifespan,
    )
    places = BoundedSemaphore(MAX_WAITING)

    def place() -> Iterator[None]:
        """A place in the line. Without a free one, the request ends at once."""
        if not places.acquire(blocking=False):
            raise HTTPException(503, TOO_MANY, headers={"Retry-After": "10"})
        try:
            yield
        finally:
            places.release()

    async def model_problem(request: Request, error: Exception) -> JSONResponse:
        """Answer with a clear message when the model is slow or not there."""
        status, message = explain(error)
        return JSONResponse({"detail": message}, status)

    for kind in MODEL_ERRORS:
        api.add_exception_handler(kind, model_problem)

    @api.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        """The start page is the documentation."""
        return RedirectResponse("/docs")

    @api.get("/health", tags=["service"])
    def health() -> dict[str, str]:
        """Is the service alive? It does not call the model."""
        return {"status": "ok"}

    @api.post("/ask", tags=["questions"], dependencies=[Depends(place)])
    def ask(question: Question, request: Request) -> Answer:
        """Answer one question."""
        return Answer(**asdict(request.app.state.assistant.ask(question.text)))

    @api.post(
        "/ask/stream",
        tags=["questions"],
        response_class=EventSourceResponse,
        dependencies=[Depends(place)],
    )
    def ask_stream(question: Question, request: Request) -> Iterator[ServerSentEvent]:
        """Answer piece by piece.

        `token` events hold the next piece. The last event is `done` with the final answer, or
        `error` with a message. Always show the answer of `done`: it passed the output checks.
        """
        try:
            for item in request.app.state.assistant.stream(question.text):
                if isinstance(item, Reply):
                    yield ServerSentEvent(data=asdict(item), event="done")
                else:
                    yield ServerSentEvent(data=item, event="token")
        except MODEL_ERRORS as error:
            # The answer has already started, so the status code cannot change any more.
            yield ServerSentEvent(data=explain(error)[1], event="error")

    @api.post("/feedback", tags=["questions"], status_code=204)
    def feedback(feedback: Feedback, request: Request) -> None:
        """Save what a user thinks of an answer. Bad answers are the best new test questions."""
        request.app.state.assistant.traces.write(step="feedback", **feedback.model_dump())

    return api


api = create_app()

if __name__ == "__main__":
    uvicorn.run(api, port=int(os.getenv("PORT", "7873")))
