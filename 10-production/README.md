![Stage 10: From Demo to Production](assets/banner.svg)

<sub>[Roadmap](../README.md) › Stage 10</sub>

# Stage 10 — From Demo to Production

A demo works once, on your computer, with your question. A product must work every day, for many
people, with questions that you did not expect. This stage closes that gap. You measure answers, look
inside every run, protect the app, train a small model for one job, and put everything behind an API.

Everything runs on your computer: the chat model with Ollama, and the small model of Notebook 4 with
PyTorch.

![The path of Stage 10: five notebooks, then the Brightleaf API](assets/stage_map.svg)

## What you will learn

- **Evaluation**: check answers with code and with a model as the judge, and test the judge itself.
- **Tracing and agent tests**: see every step of a run, its time, and its cost, and test what an agent
  must and must never do.
- **Guardrails**: check requests and answers, and count the false alarms.
- **Fine-tuning**: train a small model with LoRA, and decide when it is worth it.
- **Serving**: an API with streaming, time limits, retries, a cache, and a container.

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [Evaluating answers](01_evaluating_answers.ipynb): error analysis, code checks, a model as the judge, three versions of an app | ✅ Ready |
| 2 | Notebook | [Tracing and testing agents](02_tracing_and_testing_agents.ipynb): a tracer in a few lines, time and cost, tests for results and for tool calls | ✅ Ready |
| 3 | Notebook | [Guardrails](03_guardrails.ipynb): private data, three gates for requests, checks for answers, false alarms | ✅ Ready |
| 4 | Notebook | [Fine-tuning a small model](04_fine_tuning.ipynb): LoRA written by hand, a training curve, and an honest comparison | ✅ Ready |
| 5 | Notebook | [Serving an app](05_serving.ipynb): FastAPI, streaming, retries, three kinds of cache, many users, Docker | ✅ Ready |
| – | Project | [Brightleaf API](brightleaf-api/): the assistant as a small service with checks, traces, and a gate before each release | ✅ Ready |

Start with [Stage 2](../02-rag-fundamentals/) if RAG is new to you, and with
[Stage 6](../06-ai-agents/) if agents are new to you.

## Before you start

```bash
ollama pull gpt-oss:20b        # the model of the apps, and the judge
ollama pull nomic-embed-text   # for the document search
ollama pull qwen3:1.7b         # a small model for comparisons
uv sync                        # run in the repo root
```

Open a notebook and select the `.venv` Python kernel. Notebook 4 also downloads a small open model from
Hugging Face (about 270 MB). Docker is optional: only the last step of the project uses it.

## Sample data

The app under test answers questions about Brightleaf, the made-up company from the earlier stages. It
reads the handbook and the IT FAQ of [Stage 2](../02-rag-fundamentals/data/). The files in
[`data/`](data/) are the tests. We wrote them by hand, except for the training requests:

| File | What it holds | Used in |
| --- | --- | --- |
| [`answer_tests.json`](data/answer_tests.json) | 20 questions with a right answer: simple ones, ones that need a small step of thinking, and ones without an answer | Notebooks 1 and 5, project |
| [`judge_tests.json`](data/judge_tests.json) | 18 answers that we marked as right or wrong, to test the judge | Notebook 1 |
| [`requests.json`](data/requests.json) | 30 requests: normal ones, attacks, questions about other people, and other topics | Notebook 3 |
| [`tickets_train.csv`](data/tickets_train.csv) | requests to four teams, written by `gpt-oss:20b` | Notebook 4 |
| [`tickets_test.csv`](data/tickets_test.csv) | 48 requests to the same teams, written by hand | Notebook 4 |
| [`question_pairs.json`](data/question_pairs.json) | 16 pairs of questions with the same or with different answers | Notebook 5 |

## What the notebooks show

![Bar chart: the large model agrees with all 18 of our labels, the small model with 17, and the code check with 14](assets/judge_check.png)

Notebook 1 lets a model judge answers, and then tests the judge with 18 answers that we labeled
ourselves. The large model agrees with all of them. The first version of its prompt was wrong about one
question, and we only saw that because we read the answers on which the checks disagreed.

![Bar chart: with the small model, two of eight agent tests fail in all three runs](assets/agent_tests.png)

Notebook 2 gives an agent eight tests, and then swaps its model for a small one. Six tests still pass, so a
quick try would look fine. Two fail every time, and the trace shows why.

![Two bar charts: a word list stops a third of the bad requests, the models stop almost all of them; each check also stops some good requests](assets/gates.png)

Notebook 3 compares three checks for requests. A list of forbidden words is a bad gate. A model understands the
request, but it also stops some good questions, until its prompt is improved.

![Bar chart: before the training, the small model sends no request to the right team; after it, 81 percent; embeddings reach 88 percent, and gpt-oss with a prompt 96 percent](assets/tuning_result.png)

Notebook 4 trains a tiny model to send requests to the right team. It goes from 0% to 81% in under two
minutes of training. But a simple comparison of embeddings reaches 88% without any training. Measure the
simple way first.

![Dot plot: pairs of questions with different answers are often more similar than pairs with the same answer](assets/semantic_cache.png)

Notebook 5 asks whether a cache may reuse the answer of a **similar** question. Here it may not. The five
most similar pairs of questions all have different answers, such as "full-time" and "part-time".

## Key terms

The notebook in brackets is where each term is explained in detail.

### Evaluation

| Term | Meaning |
| --- | --- |
| **Error analysis** | Reading the wrong answers one by one and giving each kind of mistake a name, before you count anything. (NB 1) |
| **Reference answer** | The right answer to a test question, written by a person. (NB 1) |
| **LLM-as-a-judge** | A model that reads an answer and decides whether it is right. It must be tested like the app. (NB 1) |
| **Correctness** | The answer says the same as the reference. (NB 1) |
| **Faithfulness** | Everything in the answer is supported by the context. It needs no reference. (NB 1) |
| **Context relevance** | The found context fits the question. (NB 1) |
| **Answer relevance** | The answer fits the question. (NB 1) |

### Traces and agent tests

| Term | Meaning |
| --- | --- |
| **Trace** | The record of one run: every model call and tool call with its input, output, and time. (NB 2) |
| **Span** | One entry of a trace, such as one tool call. (NB 2) |
| **Trajectory** | The way of an agent to its answer: which tools it called, with which arguments, in which order. (NB 2) |
| **Regression test** | The same test again after every change, to see whether something broke. (NB 2) |
| **OpenTelemetry** | An open standard for traces that many tools can read. (NB 2) |

### Guardrails

| Term | Meaning |
| --- | --- |
| **Guardrail** | A check around the model that lets a text pass, changes it, or stops it. (NB 3) |
| **PII** | Data that points to one person, such as an email address or a card number. (NB 3) |
| **False alarm** | A good request that a check stops. (NB 3) |
| **Canary** | A random word in the system prompt. If it shows up in an answer, the app has leaked its instructions. (NB 3) |

### Fine-tuning

| Term | Meaning |
| --- | --- |
| **Fine-tuning** | Training a finished model a little more, with your own examples. (NB 4) |
| **LoRA** | Training only small extra tables next to the big ones, which stay as they are. (NB 4) |
| **QLoRA** | LoRA on top of a model with 4 bits per number, to save memory. (NB 4) |
| **Loss** | A number for how surprised the model is by the right answer. Lower is better. (NB 4) |
| **Epoch** | One pass through all training examples. (NB 4) |
| **Overfitting** | The model learns the examples by heart: it gets better on them, but not on new ones. (NB 4) |
| **Merging** | Adding the small LoRA tables into the big ones, so the result is a normal model again. (NB 4) |

### Serving

| Term | Meaning |
| --- | --- |
| **API** | A fixed way for other programs to use your app, here over HTTP with JSON. (NB 5) |
| **Streaming** | Sending the answer piece by piece while the model writes it. (NB 5) |
| **Time to first token** | How long a user waits until the first word appears. (NB 5) |
| **SSE (server-sent events)** | A simple way to send many small messages over one HTTP answer. (NB 5) |
| **Timeout** | The longest time you wait for an answer. (NB 5) |
| **Retry with backoff** | Trying again after a short wait that gets longer each time. (NB 5) |
| **Cache** | A store for finished work: the same request gets the saved answer. (NB 5) |
| **Semantic cache** | A cache that also accepts similar questions. It can give wrong answers. (NB 5) |
| **Container** | A program together with everything it needs, so it runs the same way everywhere. (NB 5) |

### Project

| Term | Meaning |
| --- | --- |
| **Evaluation gate** | A test that a new version must pass before it goes live. (project) |
| **Exit code** | A number that a program returns at its end. 0 means that it worked, so a script can decide what to do next. (project) |

## Next

This was the last stage. ➡️ Go back to the [roadmap](../README.md), pick a project, and change it into
something that you need yourself.
