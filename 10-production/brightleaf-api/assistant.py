"""The assistant behind the API: check, search, answer, check again, and write a trace.

This module has no web code, so the evaluation gate and the tests use it directly.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

from cache import AnswerCache
from guards import (
    answer_problems,
    make_gate,
    make_support_check,
    new_numbers,
    remove_private_data,
)
from langchain_core.documents import Document
from traces import TraceFile

from roadmap import get_chat_model, get_embeddings, get_settings
from roadmap.config import REPO_ROOT
from roadmap.loaders import load_html, load_text

PROMPT_VERSION = "1"  # change it together with SYSTEM, so old answers leave the cache
SYSTEM = (
    "You answer questions from Brightleaf employees, using only the context below. The answer may "
    "be a yes or a no, or may need a small step of reasoning from the context. Only if the context "
    "does not cover the question, say: I don't know. Keep answers short.\n\nContext:\n{context}"
)
NOT_ALLOWED = (
    "I can only help with questions about working at Brightleaf, such as leave, travel, and IT."
)
NOT_SURE = "I am not sure about this one. Please ask People Operations."

DOCS = REPO_ROOT / "02-rag-fundamentals" / "data"
TRACES = Path(__file__).parent / ".cache" / "traces.jsonl"
MODEL_SECONDS = 60  # the longest time we wait for the next piece of an answer
TRIES = 3


@dataclass(frozen=True)
class Reply:
    """The final answer to one request, and how it came about.

    `step` is the step that decided: "answered", "cache", "gate", or "output checks".
    """

    id: str
    answer: str
    sources: list[str] = field(default_factory=list)
    step: str = "answered"
    seconds: float = 0.0


def section(doc: Document) -> str:
    """Where a chunk comes from: its file and its first line, such as "handbook.md: 3. Vacation"."""
    first = doc.page_content.strip().splitlines()[0].lstrip("# ").strip()
    return f"{doc.metadata.get('source', 'document')}: {first[:60]}"


class Assistant:
    """Answers questions. Every part comes from outside, so the tests can replace the model."""

    def __init__(
        self,
        search: Callable[[str], list[Document]],
        model,
        gate: Callable[[str], bool],
        supported: Callable[[str, str, str], bool],
        cache: AnswerCache,
        traces: TraceFile,
        pause: Callable[[float], None] = time.sleep,
    ):
        """Keep the parts. `pause` waits between two tries."""
        self.search, self.model = search, model
        self.gate, self.supported = gate, supported
        self.cache, self.traces, self.pause = cache, traces, pause

    def ask(self, question: str) -> Reply:
        """Answer a question in one piece."""
        *_, reply = self.stream(question)
        return reply

    def stream(self, question: str) -> Iterator[str | Reply]:
        """Answer piece by piece. The last item is always a `Reply` with the final answer.

        The output checks need the whole answer. So a client shows the pieces while they come,
        and then replaces them with the answer in the `Reply`.
        """
        request_id, start = uuid4().hex[:12], time.perf_counter()
        question = remove_private_data(question)
        used = {"tokens_in": 0, "tokens_out": 0}

        def finish(answer: str, step: str, sources: list[str], **more) -> Reply:
            """Build the reply and write the trace."""
            seconds = round(time.perf_counter() - start, 3)
            reply = Reply(request_id, answer, sources, step, seconds)
            self.traces.write(**asdict(reply), question=question, **used, **more)
            return reply

        saved = self.cache.get(question)
        if saved:
            yield finish(saved["answer"], "cache", saved["sources"])
            return
        if not self.gate(question):
            yield finish(NOT_ALLOWED, "gate", [])
            return

        docs = self.search(question)
        context = "\n\n---\n\n".join(doc.page_content for doc in docs)
        messages = [("system", SYSTEM.format(context=context)), ("user", question)]
        pieces = []
        for piece in self._pieces(messages):
            usage = getattr(piece, "usage_metadata", None) or {}
            used["tokens_in"] += usage.get("input_tokens", 0)
            used["tokens_out"] += usage.get("output_tokens", 0)
            if piece.text:
                pieces.append(piece.text)
                yield piece.text

        answer = "".join(pieces).strip()
        sources = list(dict.fromkeys(section(doc) for doc in docs))
        problems = answer_problems(answer)
        unknown = new_numbers(question, answer, context)
        # The cheap check finds every new number. Only then the model has to look at the answer.
        if unknown and not problems and not self.supported(question, answer, context):
            problems = [f"numbers without a source: {', '.join(unknown)}"]
        if problems:
            # The trace keeps the blocked answer, so a person can see what went wrong.
            yield finish(NOT_SURE, "output checks", [], problems=problems, blocked=answer)
            return
        self.cache.put(question, {"answer": answer, "sources": sources})
        yield finish(answer, "answered", sources)

    def _pieces(self, messages: list) -> Iterator:
        """The pieces of the model's answer. A lost connection is tried again.

        After the first piece there is no second try: the user would see the text twice.
        """
        for attempt in range(1, TRIES + 1):
            started = False
            try:
                for piece in self.model.stream(messages):
                    started = True
                    yield piece
                return
            except ConnectionError:
                if started or attempt == TRIES:
                    raise
                self.pause(0.5 * 2 ** (attempt - 1))


def build_assistant(traces: str | Path = TRACES) -> Assistant:
    """The real assistant: Ollama models, and Brightleaf's handbook and IT FAQ."""
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN, chunk_size=500, chunk_overlap=50
    )
    documents = load_text(DOCS / "handbook.md") + load_html(DOCS / "it_faq.html")
    store = InMemoryVectorStore.from_documents(
        splitter.split_documents(documents), get_embeddings()
    )
    model = get_chat_model(client_kwargs={"timeout": MODEL_SECONDS})
    newest = max(path.stat().st_mtime for path in (DOCS / "handbook.md", DOCS / "it_faq.html"))
    version = f"{get_settings().chat_model}|prompt {PROMPT_VERSION}|documents {newest:.0f}"
    return Assistant(
        search=lambda question: store.similarity_search(question, k=3),
        model=model,
        gate=make_gate(model),
        supported=make_support_check(model),
        cache=AnswerCache(version),
        traces=TraceFile(traces),
    )
