"""DocChat: answer questions about your documents with a LangGraph workflow.

The graph (Notebooks 1 to 3):

1. **retrieve** (code): hybrid search, vector + BM25 merged with reciprocal rank fusion (Stage 4).
2. **check_relevance** (model): can these chunks answer the question at all? If not, the run
   ends with one fixed sentence, and no answer is made up.
3. **research** (model): an answer from the chunks only, with numbered citations like [2].
4. **verify** (model): is every statement supported by the chunks? If not, the problems go back
   to `research` as feedback, once (a round limit, Notebook 2).

The three model steps are plain functions that the graph receives, so the tests can run the
whole graph with fakes, without Ollama. This module has no web UI code.
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from roadmap import get_chat_model, get_embeddings
from roadmap.loaders import load_file

NO_ANSWER = "The documents do not cover this question."
MAX_ATTEMPTS = 2  # research at most twice: the first answer and one revision


@dataclass(frozen=True)
class Chunk:
    """A piece of a document that knows where it comes from."""

    text: str
    source: str  # file name, and the page for PDFs


def load_chunks(paths: Sequence[str | Path], size: int = 800, overlap: int = 100) -> list[Chunk]:
    """Read the files and cut them into chunks. Each chunk knows its file (and page)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = []
    for path in paths:
        for document in load_file(path):
            page = document.metadata.get("page")  # load_pdf counts from 1; other files have none
            source = Path(path).name + (f", page {page}" if page else "")
            chunks += [Chunk(text, source) for text in splitter.split_text(document.page_content)]
    return chunks


def words(text: str) -> list[str]:
    """The words of a text in small letters, without punctuation."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Okapi BM25 keyword scores (Stage 4), small enough to read in one go."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(words(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / max(len(self.docs), 1)
        frequency = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in frequency.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> np.ndarray:
        """The keyword score of every text for a query."""
        result = np.zeros(len(self.docs))
        for word in set(words(query)):
            idf = self.idf.get(word)
            if idf is None:
                continue
            for i, doc in enumerate(self.docs):
                tf = doc[word]
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
                    result[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return result


class Index:
    """Hybrid search over chunks: vector and BM25 ranks, merged with reciprocal rank fusion."""

    def __init__(self, chunks: Sequence[Chunk], embed: Callable[[list[str]], Sequence]):
        if not chunks:
            raise ValueError("There are no chunks to index.")
        self.chunks = list(chunks)
        self.embed = embed
        vectors = np.array(embed([c.text for c in self.chunks]))
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.bm25 = BM25([c.text for c in self.chunks])

    def search(self, query: str, k: int = 4, candidates: int = 10) -> list[Chunk]:
        """The best k chunks of both rankings together."""
        vector = np.array(self.embed([query])[0])
        by_vector = np.argsort(-(self.vectors @ (vector / np.linalg.norm(vector))))[:candidates]
        scores = self.bm25.scores(query)
        by_words = [i for i in np.argsort(-scores)[:candidates] if scores[i] > 0]  # a match only
        fused: dict[int, float] = {}
        for ranking in (by_vector, by_words):
            for rank, i in enumerate(ranking):  # reciprocal rank fusion, k = 60
                fused[int(i)] = fused.get(int(i), 0.0) + 1 / (60 + rank + 1)
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [self.chunks[i] for i in best]


def numbered(chunks: Sequence[Chunk]) -> str:
    """The chunks as numbered excerpts, so that an answer can cite [2]."""
    return "\n\n".join(f"[{i}] ({c.source})\n{c.text}" for i, c in enumerate(chunks, 1))


# ---------------------------------------------------------------- the model steps


# The next two classes are forms that a model fills. They have no docstrings, because
# Pydantic would send them to the model.
class Relevance(BaseModel):
    relevant: bool = Field(description="true if the excerpts answer the question or a part of it")


class Verdict(BaseModel):
    supported: bool = Field(description="true if every statement is supported by the excerpts")
    problems: list[str] = Field(description="each unsupported or wrong statement, with a fix")


RELEVANCE_PROMPT = (
    "Question: {question}\n\nExcerpts from the user's documents:\n{excerpts}\n\nDo the excerpts "
    "help to answer the question? Answer true if they give at least one useful fact for it, even "
    "if the answer is not complete or only covers one part of the question. Answer false only if "
    "nothing in them helps."
)
RESEARCH_PROMPT = (
    "Answer the question with the excerpts below only. After each statement, cite the excerpt "
    "number in brackets, like [2]. Take every number and name from the excerpts. If the excerpts "
    "answer only a part, say which part is missing. Keep the answer short.\n\nQuestion: "
    "{question}\n\nExcerpts:\n{excerpts}{feedback}"
)
VERIFY_PROMPT = (
    "Check the answer against the excerpts. A statement is supported only if an excerpt says it. "
    "List every statement that is not supported or is wrong. A sentence that says the excerpts do "
    "not cover something is not a problem when it is true.\n\nQuestion: {question}\n\n"
    "Excerpts:\n{excerpts}\n\nAnswer:\n{answer}"
)


def model_steps(model=None) -> dict[str, Callable]:
    """The three model steps with gpt-oss."""
    model = model or get_chat_model(max_tokens=4096)
    judge = model.with_structured_output(Relevance)
    checker = model.with_structured_output(Verdict)

    def check(question: str, chunks: Sequence[Chunk]) -> bool:
        prompt = RELEVANCE_PROMPT.format(question=question, excerpts=numbered(chunks))
        return Relevance.model_validate(judge.invoke(prompt)).relevant

    def research(question: str, chunks: Sequence[Chunk], problems: Sequence[str]) -> str:
        feedback = ""
        if problems:
            feedback = "\n\nA reviewer found problems in your last answer; fix them:\n" + "\n".join(
                f"- {p}" for p in problems
            )
        prompt = RESEARCH_PROMPT.format(
            question=question, excerpts=numbered(chunks), feedback=feedback
        )
        answer = str(model.invoke(prompt).content).strip()
        return answer.replace("【", "[").replace("】", "]")  # gpt-oss sometimes uses these

    def verify(question: str, chunks: Sequence[Chunk], answer: str) -> Verdict:
        prompt = VERIFY_PROMPT.format(question=question, excerpts=numbered(chunks), answer=answer)
        return Verdict.model_validate(checker.invoke(prompt))

    return {"check": check, "research": research, "verify": verify}


# ---------------------------------------------------------------- the graph


class DocChatState(TypedDict, total=False):
    """The data that travels through the graph."""

    question: str
    chunks: list[Chunk]
    relevant: bool
    answer: str
    verdict: Verdict
    attempts: int


def build_graph(index: Index, steps: dict[str, Callable], k: int = 4):
    """The graph: retrieve, check_relevance, research, verify, and one more research if needed."""

    def retrieve(state: DocChatState) -> dict:
        return {"chunks": index.search(state["question"], k=k), "attempts": 0}

    def check_relevance(state: DocChatState) -> dict:
        relevant = steps["check"](state["question"], state["chunks"])
        return {"relevant": relevant} if relevant else {"relevant": False, "answer": NO_ANSWER}

    def research(state: DocChatState) -> dict:
        verdict = state.get("verdict")
        problems = verdict.problems if verdict and not verdict.supported else []
        answer = steps["research"](state["question"], state["chunks"], problems)
        return {"answer": answer, "attempts": state["attempts"] + 1}

    def verify(state: DocChatState) -> dict:
        return {"verdict": steps["verify"](state["question"], state["chunks"], state["answer"])}

    def after_check(state: DocChatState) -> Literal["research", "__end__"]:
        return "research" if state["relevant"] else END

    def after_verify(state: DocChatState) -> Literal["research", "__end__"]:
        done = state["verdict"].supported or state["attempts"] >= MAX_ATTEMPTS
        return END if done else "research"

    graph = StateGraph(DocChatState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("check_relevance", check_relevance)
    graph.add_node("research", research)
    graph.add_node("verify", verify)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "check_relevance")
    graph.add_conditional_edges("check_relevance", after_check)
    graph.add_edge("research", "verify")
    graph.add_conditional_edges("verify", after_verify)
    return graph.compile()


def default_embed(texts: list[str]) -> list[list[float]]:
    """Embed texts with the roadmap's embedding model."""
    return get_embeddings().embed_documents(texts)


def ask(graph, question: str) -> DocChatState:
    """Run the workflow for one question and return its final state."""
    return graph.invoke({"question": question})
