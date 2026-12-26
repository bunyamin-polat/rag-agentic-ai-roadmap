"""Summarize a video and chat about it, with LlamaIndex and Ollama.

* The transcript is cut into chunks of about 500 characters, each with its start time.
* **Summary:** a short transcript goes to the model in one call. A long one does not fit into
  the model's context window. So the model writes notes on each part first, and then one summary
  from all notes (map-reduce).
* **Chat:** hybrid search (vector + BM25, Notebook 2) finds the chunks for a question. A
  follow-up question is rewritten first, so that "it" names the thing itself (Stage 2). The
  answer cites the times of the chunks it used, like [03:12].

This module has no web UI code, so it can be tested without Gradio or Ollama (see tests/).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from llama_index.core import VectorStoreIndex
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import BaseNode, TextNode
from llama_index.retrievers.bm25 import BM25Retriever
from pydantic import BaseModel, Field
from transcript import Chunk, Transcript, chunk_segments, parse_time, timed_text

from roadmap import get_settings
from roadmap.llm import supports_thinking

PART_CHARS = 12_000  # about 3,000 tokens: one summary call stays well inside the context window
NO_ANSWER = "The video does not say."

TIMES_RULE = (
    "Start each point with the time where it begins, like [03:12]. Take every time from the "
    "text above, never make one up. "
)

NOTES_PROMPT = (
    'Here is part {part} of {parts} of the transcript of a video called "{title}".\n\n'
    "{text}\n\n"
    "Write notes on this part: its five most important points, one short sentence each. "
    "{times}Write only the notes, as a list."
)

SUMMARY_PROMPT = (
    'Here is {what} of a video called "{title}".\n\n'
    "{text}\n\n"
    "Write a summary in Markdown:\n"
    "1. A short paragraph of two or three sentences: what the video is about.\n"
    "2. A list of the five to seven most important points, one short sentence each. {times}\n"
    "Use only the text above. Write only the summary, without a title."
)

CHAT_PROMPT = (
    'You answer questions about a video called "{title}", using only its summary and the '
    "transcript parts below. The answer may be a yes or a no, or may need a small step of "
    "reasoning from them. {times}If the question is unclear, ask one short question to clarify "
    "instead of guessing. Only if the summary and the parts do not cover the question, reply "
    f"with exactly this sentence and nothing else: {NO_ANSWER} Keep answers short.\n\n"
    "Summary of the whole video:\n{summary}\n\n"
    "Transcript parts:\n{context}"
)

CHAT_TIMES_RULE = (
    "After each fact, add the time of the part it comes from, like [03:12]. Take every time "
    "from the parts, never make one up. "
)

REWRITE_PROMPT = (
    "Rewrite the user's latest question so that it can be understood without the chat history: "
    "wherever it says 'it', 'one', 'that', or 'them', name the thing itself. For example, after "
    "'What is DNS?', the question 'Why do we need it?' becomes 'Why do we need DNS?'. Keep it "
    "short. Do not answer the question."
)


# A form that the model fills. It has no docstring, because Pydantic would send it to the model.
class StandaloneQuestion(BaseModel):
    question: str = Field(description="the rewritten question that can be understood on its own")


def default_llm():
    """A LlamaIndex chat model for the configured Ollama server."""
    from llama_index.llms.ollama import Ollama

    settings = get_settings()
    return Ollama(
        model=settings.chat_model,
        base_url=settings.ollama_host,
        temperature=0,
        # Only reasoning models such as gpt-oss accept a thinking level; others return an error.
        thinking="low" if supports_thinking(settings.chat_model) else None,
        context_window=8192,
        request_timeout=300,
    )


def default_embed_model():
    """A LlamaIndex embedding model for the configured Ollama server."""
    from llama_index.embeddings.ollama import OllamaEmbedding

    settings = get_settings()
    return OllamaEmbedding(
        model_name=settings.embed_model, base_url=settings.ollama_host, embed_batch_size=32
    )


def split_parts(chunks: Sequence[Chunk], max_chars: int = PART_CHARS) -> list[list[Chunk]]:
    """Group chunks into parts of at most `max_chars` characters, keeping their order."""
    parts: list[list[Chunk]] = [[]]
    size = 0
    for chunk in chunks:
        if parts[-1] and size + len(chunk.text) > max_chars:
            parts.append([])
            size = 0
        parts[-1].append(chunk)
        size += len(chunk.text)
    return parts


_TIME = re.compile(r"\[((?:\d{1,2}:)?\d{1,2}:\d{2})\](?!\()")


def with_links(text: str, transcript: Transcript) -> str:
    """Turn every [03:12] into a Markdown link that starts the YouTube video at that time."""
    if not transcript.youtube:
        return text
    return _TIME.sub(lambda m: f"[{m.group(1)}]({transcript.link(parse_time(m.group(1)))})", text)


@dataclass
class Video:
    """A transcript that is ready for questions: its chunks, its search, and its summary."""

    transcript: Transcript
    chunks: list[Chunk]
    retriever: QueryFusionRetriever
    summary: str = ""


class VideoChat:
    """Indexes video transcripts, summarizes them, and answers questions about them.

    Every video is indexed once and kept in memory by its id, so loading it again or asking many
    questions does not repeat the slow embedding step. The models are created on first use;
    tests pass fakes instead.
    """

    def __init__(
        self,
        llm=None,
        embed_model=None,
        chunk_size: int = 500,
        top_k: int = 4,
        candidates: int = 10,
        max_history: int = 6,
        part_chars: int = PART_CHARS,
    ):
        self._llm = llm
        self._embed_model = embed_model
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.candidates = candidates
        self.max_history = max_history
        self.part_chars = part_chars
        self._videos: dict[str, Video] = {}

    @property
    def llm(self):
        """The chat model, created on first use."""
        if self._llm is None:
            self._llm = default_llm()
        return self._llm

    @property
    def embed_model(self):
        """The embedding model, created on first use."""
        if self._embed_model is None:
            self._embed_model = default_embed_model()
        return self._embed_model

    # ------------------------------------------------------------ index

    def get(self, video_id: str) -> Video | None:
        """A video that was added before, or None."""
        return self._videos.get(video_id)

    def add(self, transcript: Transcript) -> Video:
        """Chunk and index a transcript. A video that was added before is reused."""
        if transcript.video_id in self._videos:
            return self._videos[transcript.video_id]

        chunks = chunk_segments(transcript.segments, self.chunk_size)
        nodes: list[BaseNode] = [
            TextNode(
                text=chunk.text,
                id_=f"{transcript.video_id}-{i:04d}",
                metadata={"index": i},
                # The index is for us; keep it out of the embeddings and the BM25 words.
                excluded_embed_metadata_keys=["index"],
                excluded_llm_metadata_keys=["index"],
            )
            for i, chunk in enumerate(chunks)
        ]
        # Each retriever hands over more candidates than we keep, so a chunk that both rank
        # just below the top still gets a fused score (Notebook 2).
        candidates = min(max(self.candidates, self.top_k), len(nodes))
        vector = VectorStoreIndex(nodes, embed_model=self.embed_model).as_retriever(
            similarity_top_k=candidates
        )
        bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=candidates)
        retriever = QueryFusionRetriever(
            [vector, bm25],
            llm=self.llm,  # required, but not used with num_queries=1
            mode="reciprocal_rerank",
            num_queries=1,
            similarity_top_k=min(self.top_k, len(nodes)),
            use_async=False,
        )
        self._videos[transcript.video_id] = Video(transcript, chunks, retriever)
        return self._videos[transcript.video_id]

    # ------------------------------------------------------------ summary

    def summarize(self, video: Video, progress: Callable[[int, int], None] | None = None) -> str:
        """Summarize the whole video. `progress(step, steps)` is called before each model call."""
        if video.summary:
            return video.summary
        transcript = video.transcript
        times = TIMES_RULE if transcript.has_times else ""
        parts = split_parts(video.chunks, self.part_chars)
        steps = len(parts) + 1 if len(parts) > 1 else 1

        if len(parts) == 1:
            what, text = "the transcript", timed_text(parts[0])
        else:
            notes = []
            for number, part in enumerate(parts, 1):
                if progress:
                    progress(number, steps)
                prompt = NOTES_PROMPT.format(
                    part=number,
                    parts=len(parts),
                    title=transcript.title,
                    text=timed_text(part),
                    times=times,
                )
                notes.append(f"Notes on part {number}:\n{self._complete(prompt)}")
            what, text = "notes on each part of the transcript", "\n\n".join(notes)

        if progress:
            progress(steps, steps)
        prompt = SUMMARY_PROMPT.format(what=what, title=transcript.title, text=text, times=times)
        video.summary = self._complete(prompt)
        return video.summary

    def _complete(self, prompt: str) -> str:
        return self.llm.complete(prompt).text.strip()

    # ------------------------------------------------------------ chat

    def rewrite(self, question: str, history: Sequence[ChatMessage]) -> str:
        """Turn a follow-up question into a standalone question."""
        messages = [
            ChatMessage(role="system", content=REWRITE_PROMPT),
            *history,
            ChatMessage(role="user", content=question),
        ]
        response = self.llm.as_structured_llm(StandaloneQuestion).chat(messages)
        return StandaloneQuestion.model_validate(response.raw).question

    def retrieve(
        self, video: Video, question: str, history: Sequence[ChatMessage] = ()
    ) -> list[Chunk]:
        """Find the chunks for a question, in the order they appear in the video.

        A follow-up is searched twice: as a standalone question, and with the user's previous
        question, so the chunks behind the last answer stay in the prompt.
        """
        searches = [(question, self.top_k)]
        if history:
            previous = [str(m.content) for m in history if m.role == MessageRole.USER]
            searches = [(self.rewrite(question, history), self.top_k)]
            if previous:
                searches.append((previous[-1], 2))

        found: dict[int, Chunk] = {}
        for query, limit in searches:
            for hit in video.retriever.retrieve(query)[:limit]:
                index = hit.node.metadata["index"]
                found[index] = video.chunks[index]
        return [found[index] for index in sorted(found)]

    def ask(
        self, video: Video, question: str, history: Sequence[ChatMessage] = ()
    ) -> tuple[list[Chunk], Iterator[str]]:
        """Find the chunks for a question and start streaming the answer.

        Returns the chunks (the sources) and an iterator of answer pieces.
        """
        history = list(history)[-self.max_history :]
        chunks = self.retrieve(video, question, history)
        transcript = video.transcript
        system = CHAT_PROMPT.format(
            title=transcript.title,
            times=CHAT_TIMES_RULE if transcript.has_times else "",
            summary=video.summary or "(not available)",
            context=timed_text(chunks),
        )
        messages = [
            ChatMessage(role="system", content=system),
            *history,
            ChatMessage(role="user", content=question),
        ]
        stream = (response.delta or "" for response in self.llm.stream_chat(messages))
        return chunks, stream
