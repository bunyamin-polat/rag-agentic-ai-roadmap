![Stage 7: LangGraph](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 7 — LangGraph](../README.md) › DocChat</sub>

# DocChat

**Stage 7 project.** Ask questions about your own documents. A LangGraph workflow first checks
whether the documents cover the question at all, then answers with numbered citations, and
then verifies every statement against the sources. A question the documents do not cover gets
one fixed sentence instead of a made-up answer.

![DocChat screenshot](assets/screenshot.png)

## How it works

![Retrieve, check the relevance, answer with citations, and verify, with one revision if needed](assets/how_it_works.svg)

1. **Documents.** Upload PDF, Markdown, text, or HTML files, or use the Brightleaf handbook and
   IT FAQ from Stage 2. They are cut into chunks of about 800 characters, and each chunk keeps
   its file name (and page, for PDFs).
2. **retrieve** (code). Hybrid search, as in Stage 4: a vector ranking (`nomic-embed-text`) and
   a BM25 keyword ranking, merged with reciprocal rank fusion. The best four chunks go on.
3. **check_relevance** (model). Do these chunks contain what the question asks? If not, the run
   ends with "The documents do not cover this question." This costs one short model call, and
   no answer is written.
4. **research** (model). An answer from the chunks only, with a citation like [2] after each
   statement. If a part is missing, the answer says so.
5. **verify** (model). Every statement is checked against the chunks. Unsupported statements go
   back to `research` as feedback, once: the run ends after the second draft at the latest
   (a round limit, Notebook 2).
6. **The answer.** The chat shows the answer, a closed **📄 Sources** box with the chunks, and a
   **🔎 Verification** box.

The three model steps are plain functions that the graph receives. The tests pass fakes, so
every path of the graph runs without Ollama.

## How it does

On the Brightleaf documents, we asked seven questions, each of them twice:

- four that the documents answer (vacation days, the meal allowance abroad, work from another
  country, the help desk number),
- two that they do not cover (the company's revenue, the capital of France),
- one that mixes both (vacation days and the share price).

Six of the seven came out right in both runs. The three clear answers had the right numbers
with citations and passed the verification in the first draft. The two questions out of scope
ended after the relevance check, in under 2 seconds. The mixed question got the vacation days
and a note that the share price is not in the documents. An answered question took 3 to 8
seconds on our machine.

The help desk question is a border case. The documents give only an extension, 4400, not a
full phone number. Once, the relevance check said that the documents do not cover the
question. Once, the verifier sent the first draft back, and the second draft said that there
is only the extension 4400. The tests check the feedback path with scripted steps as well.

## What made it work

| Problem | Fix |
| --- | --- |
| A model answers questions that the documents do not cover, from memory (Notebook 2 of this stage). | A relevance check before the answer, with one fixed sentence when the documents do not cover the question. |
| An answer can mix supported and made-up statements. | A verification step after the answer, and one revision with the problems as feedback. |
| A revision can make a draft worse (Notebook 2). | A round limit: at most two drafts. |
| `gpt-oss` sometimes writes citations as 【1】. | The research step turns them into [1]. |
| The relevance check refused a question when the documents covered only one part of it. | The check asks whether the excerpts give at least one useful fact, even for one part of the question. |
| The verifier counted "the share price is not in the documents" as a problem. | The verify prompt says that a true sentence about a missing part is not a problem. |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 7 · 1 · LangGraph basics](../01_langgraph_basics.ipynb) | state, nodes, conditional edges |
| [Stage 7 · 2 · Reflection](../02_reflection.ipynb) | a critic step, feedback, and a round limit |
| [Stage 4 · 2 · Keyword search, hybrid search, and reranking](../../04-advanced-retrieval/02_llamaindex_retrievers.ipynb) | BM25 and reciprocal rank fusion |
| [Stage 2 · 2 · Loaders and chunking](../../02-rag-fundamentals/02_loaders_and_chunking.ipynb) | loading files, chunk size and overlap |

## Run it

```bash
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
uv run python 07-langgraph/docchat/app.py
```

Open <http://127.0.0.1:7870>, press **Use the Brightleaf documents** or upload your own files,
and ask a question. Use `PORT=8000` to change the port.

**Limits.** Each question is answered on its own, without the chat history. The index lives in
memory and is built again when the app starts. Scanned PDFs without a text layer cannot be
read (Stage 2). Your documents stay on your computer.

## Project structure

```text
docchat/
├── docchat.py   # chunks, BM25, hybrid search, the model steps, and the graph (no UI code)
├── app.py       # the Gradio page and its event handlers
├── assets/      # the screenshot and the diagram
└── tests/       # fake embeddings and scripted model steps: every path without Ollama
```

## Tests

```bash
uv run pytest 07-langgraph/docchat
```

The tests run without Ollama. They check:

- chunks with their file names, BM25 scores, and the hybrid search,
- a question that is answered and verified in the first draft,
- a question out of scope, which never reaches the research step,
- problems that go back to the research step once, as feedback,
- the round limit for an answer that never passes,
- the Gradio handlers: the sample documents, the source and verification boxes, and Ollama
  errors.
