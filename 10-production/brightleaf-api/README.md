![Stage 10: From Demo to Production](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 10 — From Demo to Production](../README.md) › Brightleaf API</sub>

# Brightleaf API

**Stage 10 project.** The assistant of this roadmap as a small web service. It answers questions about the
rules of Brightleaf, a made-up company. Every request goes through checks, a cache, a search, the model,
and more checks, and leaves one line in a trace file. A gate asks 20 test questions before a new version
goes live.

![The API page in the browser, with a question and its answer](assets/screenshot.png)

## How it works

![A request goes through input checks, the cache, the search, the model, and the output checks](assets/how_it_works.svg)

1. **POST /ask.** The question has 3 to 1,000 characters. FastAPI refuses everything else.
2. **Input checks.** Code removes email addresses, card numbers, and employee numbers. This happens first,
   so they never reach the model, the cache, or the trace file.
3. **Cache.** The same question gets its saved answer in a few milliseconds.
4. **The gate** (model). Requests about other topics, about private data of other people, and about the
   instructions of the assistant get one friendly sentence.
5. **Search.** The three closest parts of the handbook and the IT FAQ (Stage 2).
6. **Model.** `gpt-oss:20b` answers from these parts only. It has a time limit, and a lost connection is
   tried again.
7. **Output checks.** Every number in the answer must stand in the documents or in the question. If one does
   not, the model looks at the answer a second time: was the number computed, or invented? If it was
   invented, the user reads "I am not sure" instead.
8. **The answer** comes as JSON, or piece by piece from `/ask/stream`.

| Address | What it does |
| --- | --- |
| `POST /ask` | the answer, its sources, and the step that decided |
| `POST /ask/stream` | the same, piece by piece (server-sent events) |
| `POST /feedback` | saves whether an answer was good, with the id of the request |
| `GET /health` | says that the service is alive |
| `GET /docs` | the documentation, where you can try everything |

> 💡 The output checks need the whole answer. So a client of `/ask/stream` shows the pieces while they come,
> and then replaces them with the answer in the last event.

## How it does

We measured the service on a laptop, with one request at a time:

| Request | Time |
| --- | --- |
| A new question | 2 to 3 s |
| The same question again | about 0.01 s |
| A request that the gate stops | 1 to 2 s |
| The first word of a stream | 2 to 3 s: the gate has to decide first |

**The gate for requests** got 56 of 57 requests right: 30 requests from Notebook 3, 12 newer ones, and 15
questions with an answer in the documents. It stopped no good question. One request for a Python script
passed.

**The test before a release** asks 20 questions, and 19 come out right. It helped us at once: it found two
mistakes that no other test had shown (see below). The one that is left is not a real mistake. The test wants to read "water" in the answer about
coffee in the company car, and "No, coffee is not allowed" is right too.

## What made it work

| Problem | Fix |
| --- | --- |
| The first gate stopped good questions, such as "my laptop was stolen in Rome" and a question in German (Notebook 3). | The prompt names the normal case first and gives examples for it. Then all 42 test requests came out right. |
| The test before a release found a new false alarm: the gate stopped "How much can a hotel cost per night in a capital city?" | One more sentence at the end of the prompt did not help. A longer list of topics did (hotels, meals, courses, gifts), together with "when in doubt, allow". |
| The number check stopped a right answer: half of 900 EUR is 450 EUR, and 450 stands in no document. | A new number does not stop the answer any more. It only calls a second check by the model. So the cheap check decides when the expensive one runs. |
| A cache for **similar** questions would give wrong answers: "full-time" and "part-time" are almost the same for an embedding model (Notebook 5). | The cache accepts only the same question. Capitals, spaces, and the last mark do not matter. |
| A stream sends words before the answer is checked. | The last event holds the checked answer, and the page shows that one at the end. |
| After a lost connection, a second try could show the text twice. | A second try only happens before the first word. |
| Private data could end up in the trace file. | It is removed before anything else happens. |
| With many requests, the last user would wait for minutes. | At most eight requests at a time. The next one gets a clear "try again in a moment". |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 10 · 1 · Evaluating answers](../01_evaluating_answers.ipynb) | the test questions and the code check in the gate |
| [Stage 10 · 2 · Tracing and testing agents](../02_tracing_and_testing_agents.ipynb) | one trace line for each request |
| [Stage 10 · 3 · Guardrails](../03_guardrails.ipynb) | private data, the gate for requests, the number check |
| [Stage 10 · 5 · Serving an app](../05_serving.ipynb) | the API, the stream, retries, the cache, the limit |
| [Stage 2 · 2 · Loaders and chunking](../../02-rag-fundamentals/02_loaders_and_chunking.ipynb) | loading and cutting the documents |

## Run it

```bash
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
uv run python 10-production/brightleaf-api/app.py
```

Open <http://127.0.0.1:7873/docs>, or ask from the command line:

```bash
curl http://127.0.0.1:7873/ask -H "Content-Type: application/json" \
     -d '{"text": "Can I drink coffee in the company car?"}'
```

Use `PORT=8000` to change the port. The traces are in `.cache/traces.jsonl` in this folder.

**The gate before a release:**

```bash
uv run python 10-production/brightleaf-api/eval_gate.py
```

**In a container.** Ollama keeps running on your computer, and only the service goes into the container:

```bash
docker compose -f 10-production/brightleaf-api/compose.yaml up --build
```

**Limits.** Everybody who can reach the service can use it: a real one needs a login and a limit for each
user. The cache lives in memory, so it is empty after a restart, and two copies of the service do not
share it. The number check finds invented numbers, but not a wrong rule with right numbers.
Questions in other languages pass the gate, but the search often finds nothing for them in the English documents.

## Project structure

```text
brightleaf-api/
├── app.py           # the web service: addresses, input, errors, and the limit
├── assistant.py     # the steps of one request (no web code)
├── guards.py        # private data, the gate, and the number check
├── cache.py         # saved answers, with a size and a time limit
├── traces.py        # one line of JSON for each request
├── eval_gate.py     # 20 questions before a release
├── Dockerfile       # the recipe for the container (and compose.yaml to start it)
├── assets/          # the screenshot and the diagram
└── tests/           # a scripted model: every step runs without Ollama
```

## Tests

```bash
uv run pytest 10-production/brightleaf-api
```

The tests run without Ollama. They check:

- private data that reaches neither the model nor the trace file,
- requests that the gate stops before the answer,
- an answer with an invented number, which does not go out and is not saved, and one with a computed
  number, which does,
- the cache: other spellings, similar questions, old answers, and a full cache,
- a second try after a lost connection, and none after the first word,
- clear messages when the model is slow, missing, or not running,
- the line of waiting requests: a full one is refused, and every place is given back,
- the gate before a release, with right and wrong answers.
