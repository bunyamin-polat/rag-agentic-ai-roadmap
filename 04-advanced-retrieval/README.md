![Stage 4: Advanced Retrieval](assets/banner.svg)

<sub>[Roadmap](../README.md) › Stage 4</sub>

# Stage 4 — Advanced Retrieval

Stages 2 and 3 searched the same way every time: embed the question, keep the k closest
chunks. That works often, but not always:

- copies fill the top k,
- unrelated chunks come back when nothing fits,
- questions use other words than the documents,
- filters hide inside the question,
- exact terms get blurred by embeddings.

This stage makes the search smarter, and measures whether each change really helps.

![The path of Stage 4: three notebooks, then the YouTube Q&A project](assets/stage_map.svg)

## What you will learn

- Five smarter retrievers: **MMR** and a **score threshold**, which the vector store has built
  in, and **multi-query**, **self-query**, and **parent document**, each a few lines of Python
  around a chain.
- Keyword search with **BM25**, **hybrid search**, and **reranking**.
- How to measure retrieval with **hit@k** and **MRR**, and weigh quality against time.
- What popular ideas such as **HyDE** and **contextual chunks** really change, on the same test.
- How to summarize a text that is too long for the model, part by part (**map-reduce**, in the
  project).

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [Better retrievers](01_better_retrievers.ipynb): MMR, score threshold, multi-query, self-query, parent document | ✅ Ready |
| 2 | Notebook | [Keyword search, hybrid search, and reranking](02_llamaindex_retrievers.ipynb): BM25, hybrid search, auto-merging, two rerankers | ✅ Ready |
| 3 | Notebook | [Measuring retrieval](03_retrieval_evaluation.ipynb): a test set, hit@k, MRR, and time for six methods on two datasets, and four more ideas on the same test | ✅ Ready |
| – | Project | [YouTube Q&A](youtube-qa/): summarize a video and chat about it, with times that link into the video (Gradio) | ✅ Ready |

Start with [Stage 2](../02-rag-fundamentals/) and [Stage 3](../03-vector-databases/) if
retrievers and Chroma are new to you.

## Before you start

```bash
ollama pull nomic-embed-text   # embedding model
ollama pull gpt-oss:20b        # chat model
uv sync                        # run in the repo root
```

Notebooks 2 and 3 also download a small cross-encoder model (about 90 MB) from Hugging Face
the first time they run; no account is needed. Open a notebook and select the `.venv` Python
kernel.

## Sample data

The notebooks reuse Brightleaf's made-up knowledge base: the employee handbook and IT FAQ
from [Stage 2](../02-rag-fundamentals/data/), and the company announcements from
[Stage 3](../03-vector-databases/data/).

Notebook 3 also tests on the development set of **SQuAD v1.1** (license: CC BY-SA 4.0):
questions that people wrote about Wikipedia paragraphs. It downloads the file (about 5 MB)
once into `.cache/`.

The YouTube Q&A project comes with a made-up talk as a caption file
([`youtube-qa/data/`](youtube-qa/data/)), so you can try it without YouTube.

## What the notebooks show

![Two bar charts for six methods: how often the right chunk comes first, and how often it is among the first three](assets/retrieval_quality.png)

![Quality against time: hybrid search is almost as good as the slow LLM reranker](assets/quality_vs_time.png)

Notebook 3 measures six retrievers on 32 test questions. Hybrid search puts the right chunk
first for 94% of them, in about the time of a vector search. The LLM reranker scores best (97%
to 100% in our runs), but it takes about 5 seconds per question instead of about 20 ms. On a
second dataset, SQuAD, the order changes, so measure on your own data.

## Key terms

The notebook in brackets is where each term is explained in detail.

### Smarter retrievers

| Term | Meaning |
| --- | --- |
| **MMR** | Maximal marginal relevance: picks results one by one, each close to the question **and** different from the ones already picked. `lambda_mult` sets the balance (1 = only relevance), `fetch_k` the number of candidates. (NB 1) |
| **Near-duplicates** | Chunks with (almost) the same text, for example when the same file was indexed twice. They waste places in the top k. (NB 1) |
| **Relevance score** | A score where higher means closer. For a cosine store it is the cosine similarity. (NB 1) |
| **Score threshold** | Drops every result whose relevance score is below a limit, so the result can be empty. No limit separates good and bad matches perfectly; keep it low and measure. (NB 1) |
| **Multi-query** | The model writes the question in other words; every version is searched, and each chunk is kept once. Helps when questions and documents use different words. (NB 1) |
| **Self-query** | The model splits the question into a topic and metadata filters ("IT", "2026"), and the search uses both. (NB 1) |
| **Parent document** | Search small pieces for a precise match, then give the model the whole section (the parent) each piece came from. (NB 1) |

### Keyword search, hybrid search, and reranking

| Term | Meaning |
| --- | --- |
| **Dense retrieval** | Search with embeddings (also called **vector search**): every chunk is a vector, and closeness means similar meaning. Finds other wordings, but blurs exact numbers, codes, and names. (NB 2) |
| **Sparse retrieval** | Search with the words themselves, no embeddings (also called **keyword search**). **BM25** is the common method. (NB 2) |
| **BM25** | Scores a chunk by the question's words it contains: rare words count more than common ones, each extra repeat adds less, and shorter chunks get a small bonus. Strong for exact terms like "4400". (NB 2) |
| **Hybrid search** | Runs a dense and a sparse retriever and merges their lists, so both kinds of questions are covered. (NB 2) |
| **Reciprocal rank fusion (RRF)** | Merges ranked lists by position, not by score: each list gives a chunk `1 / (60 + rank)`, and the parts are added up. (NB 2) |
| **Hierarchical nodes** | The same text cut into several levels, from large parents to small **leaves**. (NB 2) |
| **Auto-merging** | Searches only the leaves; when enough leaves of one parent come back, it returns the parent instead. An automatic parent document retriever. (NB 2) |
| **Candidate set** | The short list from the first, fast search. A reranker only reorders this list. (NB 2) |
| **Reranking** | A second pass that reads the question and each candidate **together** and reorders the candidate set. (NB 2) |
| **Bi-encoder** | A model that turns the question and each chunk into vectors **separately**, like the embedding models of vector search. Fast, because the chunk vectors are made before anyone asks. (NB 2) |
| **Cross-encoder** | A small model trained to score how well a passage answers a question. Fast, but can be fooled by shared words. (NB 2) |
| **LLM reranker** | A chat model scores the candidates. Slower, but it understands other wordings better. (NB 2) |

### Ideas that change what gets embedded

| Term | Meaning |
| --- | --- |
| **Task prefix** | A few words in front of a text that tell the embedding model what it is for: `search_document: ` or `search_query: ` for `nomic-embed-text`. (NB 3) |
| **Contextual chunks** | A model writes one sentence about each chunk before the indexing, and both are embedded together. Also called contextual retrieval. (NB 3) |
| **HyDE** | Hypothetical document embeddings: the model writes a made-up answer, and the search looks for chunks that are close to it. (NB 3) |
| **GraphRAG** | A model builds a graph of people, things, and their connections from the documents, and the search follows its links. For questions that connect many documents. (NB 1) |

### Measuring retrieval

| Term | Meaning |
| --- | --- |
| **Test set** | Questions whose right chunk you know. Here each question comes with a short phrase that only the right chunk contains, and the questions come in three groups: the Stage 2 questions (mostly the handbook's own words), **exact terms** (numbers, names, codes), and **other words** (everyday words for the same facts). (NB 3) |
| **hit@k** | The share of questions whose right chunk is somewhere in the top k results. hit@3 matters most when the top 3 chunks go into the prompt. (NB 3) |
| **MRR** | Mean reciprocal rank: the average of 1 / rank of the right chunk, with 0 when it is missing. Rewards a high place. (NB 3) |
| **SQuAD** | An open dataset of questions that people wrote about Wikipedia paragraphs. Here the second test set: each question's paragraph is its right chunk. (NB 3) |

### YouTube Q&A project

| Term | Meaning |
| --- | --- |
| **Captions** | The words spoken in a video, line by line, each with the second it starts. Written by people or made automatically; YouTube shows them as subtitles. (Project) |
| **Map-reduce summary** | A way to summarize a text that does not fit into the [context window](../01-llm-foundations/README.md#models-and-tokens): write notes on each part (map), then one summary from all the notes (reduce). (Project) |
| **Rolling captions** | Automatic captions where every cue repeats the line before it and adds a new one. The app keeps only the new words, so no line is read twice. (Project) |

## Next

➡️ [Stage 5 — Multimodal](../05-multimodal/): speech to text, text to speech, vision models,
image generation, and multimodal embeddings.
