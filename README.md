![RAG & Agentic AI: a hands-on roadmap in ten stages](assets/banner.svg)

<p align="center">
  <a href="https://github.com/bunyamin-polat/rag-agentic-ai-roadmap/actions/workflows/ci.yml"><img src="https://github.com/bunyamin-polat/rag-agentic-ai-roadmap/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13-257DE0" alt="Python 3.12 or 3.13">
  <a href="https://ollama.com"><img src="https://img.shields.io/badge/models-local%2C%20with%20Ollama-6A4CE2" alt="Models: local, with Ollama"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16A34A" alt="License: MIT"></a>
</p>

<p align="center">
  <b><a href="#start-here">Start here</a></b> ·
  <b><a href="#the-ten-stages">Stages</a></b> ·
  <b><a href="#find-your-path">Find your path</a></b> ·
  <b><a href="#what-you-will-build">Projects</a></b> ·
  <b><a href="#what-your-computer-needs">Computer</a></b> ·
  <b><a href="#questions-and-answers">Questions</a></b>
</p>

# RAG & Agentic AI Roadmap

Learn to build apps with large language models, step by step. You start with one prompt. Then you let a
model answer from your own documents, use tools, and work in a team of agents. At the end, you test it all
and turn it into a service.

- 📓 **36 notebooks:** one idea at a time, in plain English. Every new term is explained where it first appears.
- 🧩 **15 small apps:** real code with tests, and a page that says what worked and what did not.
- 📏 **Measured, not claimed:** when a text says that one way is better, a run in the notebook shows it.
- 💻 **On your own computer:** no API keys, no accounts, and no costs. You can also just read it all here on GitHub.

**Is this for you?** You should be able to read simple Python: functions, lists, and dictionaries. You do
**not** need to know machine learning or mathematics.

## Start here

**Only reading?** Open [the first notebook](01-llm-foundations/01_prompt_engineering.ipynb). All results and
pictures are already in it.

**Trying it yourself?** Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which manages
Python, and [Ollama](https://ollama.com/download), which runs the models. Then:

```bash
git clone https://github.com/bunyamin-polat/rag-agentic-ai-roadmap.git
cd rag-agentic-ai-roadmap

uv sync                   # installs Python and all packages
ollama pull gpt-oss:20b   # downloads the main model (13 GB)
```

Ask your first question:

```bash
uv run python -c "from roadmap import ask; print(ask('What is RAG? One sentence.'))"
```

If you see an answer, everything works. Open the folder in [VS Code](https://code.visualstudio.com/), open
[Notebook 1](01-llm-foundations/01_prompt_engineering.ipynb), and select the `.venv` Python kernel. Without
VS Code, run `uv run --with jupyter jupyter lab`.

## The ten stages

![Ten stages: LLM foundations, RAG, vector databases, advanced retrieval, multimodal, agents, LangGraph, multi-agent systems, MCP, and production](assets/roadmap.svg)

| Stage | What you learn | Notebooks | Time |
| :---: | --- | :---: | :---: |
| **1** | [**LLM Foundations**](01-llm-foundations/)<br>How a model reads and writes, how to ask it well, and how to build chains and a first agent | 4 | 3 h |
| **2** | [**RAG Fundamentals**](02-rag-fundamentals/)<br>Answers from your own documents: cut them, turn them into vectors, search, and answer | 3 | 2 h |
| **3** | [**Vector Databases**](03-vector-databases/)<br>Store many vectors and search them fast, with ChromaDB and FAISS | 3 | 2 h |
| **4** | [**Advanced Retrieval**](04-advanced-retrieval/)<br>Find the right text more often, and measure how often | 3 | 2 h |
| **5** | [**Multimodal**](05-multimodal/)<br>Work with speech and images: listen, speak, see, and draw | 4 | 2 h |
| **6** | [**AI Agents**](06-ai-agents/)<br>Let a model use tools, query a database, and draw charts | 3 | 1.5 h |
| **7** | [**LangGraph**](07-langgraph/)<br>Workflows with branches, loops, memory, and a pause for a person | 4 | 2 h |
| **8** | [**Multi-Agent Systems**](08-multi-agent/)<br>Teams of agents in three ways, and when one agent is enough | 4 | 1.5 h |
| **9** | [**MCP**](09-mcp/)<br>One way to connect tools to every app, and how to do it safely | 3 | 1 h |
| **10** | [**From Demo to Production**](10-production/)<br>Test, trace, protect, tune, and serve what you built | 5 | 3 h |

The time is for reading and running the notebooks: about 20 hours in all.

<details>
<summary><b>Show all 36 notebooks</b></summary>

**[Stage 1 — LLM Foundations](01-llm-foundations/)**

1. [Prompt Engineering](01-llm-foundations/01_prompt_engineering.ipynb)
2. [LangChain Basics](01-llm-foundations/02_langchain_basics.ipynb)
3. [Memory, Tools, and Agents](01-llm-foundations/03_memory_tools_agents.ipynb)
4. [Inside a Language Model](01-llm-foundations/04_inside_a_language_model.ipynb)

**[Stage 2 — RAG Fundamentals](02-rag-fundamentals/)**

1. [The RAG Pipeline](02-rag-fundamentals/01_rag_pipeline.ipynb)
2. [Loaders and Chunking](02-rag-fundamentals/02_loaders_and_chunking.ipynb)
3. [Conversational RAG](02-rag-fundamentals/03_conversational_rag.ipynb)

**[Stage 3 — Vector Databases](03-vector-databases/)**

1. [Similarity Search by Hand](03-vector-databases/01_similarity_by_hand.ipynb)
2. [ChromaDB](03-vector-databases/02_chromadb_basics.ipynb)
3. [FAISS and Fast Indexes](03-vector-databases/03_faiss_and_ann_indexes.ipynb)

**[Stage 4 — Advanced Retrieval](04-advanced-retrieval/)**

1. [Better Retrievers](04-advanced-retrieval/01_better_retrievers.ipynb)
2. [Keyword Search, Hybrid Search, and Reranking](04-advanced-retrieval/02_llamaindex_retrievers.ipynb)
3. [Measuring Retrieval](04-advanced-retrieval/03_retrieval_evaluation.ipynb)

**[Stage 5 — Multimodal](05-multimodal/)**

1. [Speech: From Text to Sound and Back](05-multimodal/01_speech.ipynb)
2. [Vision: Asking a Model About Images](05-multimodal/02_vision.ipynb)
3. [Image Generation: Drawing from a Prompt](05-multimodal/03_image_generation.ipynb)
4. [Multimodal Embeddings: Searching Images with Words](05-multimodal/04_multimodal_embeddings.ipynb)

**[Stage 6 — AI Agents](06-ai-agents/)**

1. [Tool Calling: Letting a Model Use Your Functions](06-ai-agents/01_tool_calling.ipynb)
2. [Agents with LangChain](06-ai-agents/02_langchain_agents.ipynb)
3. [Data Agents: Questions and Charts from a Table](06-ai-agents/03_data_agents.ipynb)

**[Stage 7 — LangGraph](07-langgraph/)**

1. [LangGraph Basics: Workflows as Graphs](07-langgraph/01_langgraph_basics.ipynb)
2. [Reflection: Drafts That Check Themselves](07-langgraph/02_reflection.ipynb)
3. [ReAct as a Graph: Building the Agent Loop by Hand](07-langgraph/03_react.ipynb)
4. [Memory and Context: What the Model Sees](07-langgraph/04_memory_and_context.ipynb)

**[Stage 8 — Multi-Agent Systems](08-multi-agent/)**

1. [Workflow Patterns: Chains, Routes, Branches, and Workers](08-multi-agent/01_workflow_patterns.ipynb)
2. [CrewAI: Agents with Roles Working as a Crew](08-multi-agent/02_crewai.ipynb)
3. [BeeAI: Agents with Rules for Their Tools](08-multi-agent/03_beeai.ipynb)
4. [A Supervisor in LangGraph](08-multi-agent/04_langgraph_supervisor.ipynb)

**[Stage 9 — MCP](09-mcp/)**

1. [MCP Basics: Servers, Clients, and Messages](09-mcp/01_mcp_basics.ipynb)
2. [MCP and Agents: Tools from Several Servers](09-mcp/02_mcp_agents.ipynb)
3. [MCP Security: When Tools Bring Instructions](09-mcp/03_mcp_security.ipynb)

**[Stage 10 — From Demo to Production](10-production/)**

1. [Evaluating Answers](10-production/01_evaluating_answers.ipynb)
2. [Tracing and Testing Agents](10-production/02_tracing_and_testing_agents.ipynb)
3. [Guardrails](10-production/03_guardrails.ipynb)
4. [Fine-Tuning a Small Model](10-production/04_fine_tuning.ipynb)
5. [Serving an App](10-production/05_serving.ipynb)

</details>

## Find your path

You do not have to read everything. Pick what you want to build:

| I want to ... | Go this way |
| --- | --- |
| **learn it all from the beginning** | [Stage 1](01-llm-foundations/), and then one stage after the other |
| **chat with my own documents** | [Stage 1](01-llm-foundations/) (Notebooks 1 and 2) → [Stage 2](02-rag-fundamentals/) → [Stage 4](04-advanced-retrieval/) → [DocChat](07-langgraph/docchat/) |
| **build agents that do things** | [Stage 1](01-llm-foundations/) → [Stage 6](06-ai-agents/) → [Stage 7](07-langgraph/) → [Stage 8](08-multi-agent/) and [Stage 9](09-mcp/) |
| **work with images and sound** | [Stage 1](01-llm-foundations/) (Notebooks 1 and 2) → [Stage 2](02-rag-fundamentals/) → [Stage 5](05-multimodal/) |
| **know how a model works inside** | [Inside a language model](01-llm-foundations/04_inside_a_language_model.ipynb) → [Fine-tuning a small model](10-production/04_fine_tuning.ipynb) |
| **make my own app ready for users** | [Stage 10](10-production/), when you know the basics of RAG and agents |

## What you will build

Click on a picture to see how the app works, what it can do, and where its limits are.

<table>
  <tr>
    <td width="33%" align="center" valign="top"><a href="01-llm-foundations/message-analyzer/"><img src="assets/gallery/message-analyzer.png" alt="Screenshot of Message Analyzer"></a><br><b><a href="01-llm-foundations/message-analyzer/">Message Analyzer</a></b><br><sub>Turn a customer message into data</sub></td>
    <td width="33%" align="center" valign="top"><a href="02-rag-fundamentals/pdf-qa-bot/"><img src="assets/gallery/pdf-qa-bot.png" alt="Screenshot of PDF Q&amp;A Bot"></a><br><b><a href="02-rag-fundamentals/pdf-qa-bot/">PDF Q&amp;A Bot</a></b><br><sub>Ask a PDF, and see the page of the answer</sub></td>
    <td width="33%" align="center" valign="top"><a href="02-rag-fundamentals/profile-chat/"><img src="assets/gallery/profile-chat.png" alt="Screenshot of Profile Chat"></a><br><b><a href="02-rag-fundamentals/profile-chat/">Profile Chat</a></b><br><sub>Ask questions about a person's career</sub></td>
  </tr>
  <tr>
    <td width="33%" align="center" valign="top"><a href="03-vector-databases/food-recommender/"><img src="assets/gallery/food-recommender.png" alt="Screenshot of Food Recommender"></a><br><b><a href="03-vector-databases/food-recommender/">Food Recommender</a></b><br><sub>Find dishes by meaning, with filters for diets</sub></td>
    <td width="33%" align="center" valign="top"><a href="03-vector-databases/semantic-search/"><img src="assets/gallery/semantic-search.png" alt="Screenshot of Semantic Search"></a><br><b><a href="03-vector-databases/semantic-search/">Semantic Search</a></b><br><sub>Search 21,000 paragraphs by meaning</sub></td>
    <td width="33%" align="center" valign="top"><a href="04-advanced-retrieval/youtube-qa/"><img src="assets/gallery/youtube-qa.png" alt="Screenshot of YouTube Q&amp;A"></a><br><b><a href="04-advanced-retrieval/youtube-qa/">YouTube Q&amp;A</a></b><br><sub>Sum up a video, and jump to the right moment</sub></td>
  </tr>
  <tr>
    <td width="33%" align="center" valign="top"><a href="05-multimodal/meeting-assistant/"><img src="assets/gallery/meeting-assistant.png" alt="Screenshot of Meeting Assistant"></a><br><b><a href="05-multimodal/meeting-assistant/">Meeting Assistant</a></b><br><sub>Turn a recording into minutes and tasks</sub></td>
    <td width="33%" align="center" valign="top"><a href="05-multimodal/image-qa/"><img src="assets/gallery/image-qa.png" alt="Screenshot of Image Q&amp;A"></a><br><b><a href="05-multimodal/image-qa/">Image Q&amp;A</a></b><br><sub>Add a photo and chat about it</sub></td>
    <td width="33%" align="center" valign="top"><a href="05-multimodal/style-finder/"><img src="assets/gallery/style-finder.png" alt="Screenshot of Style Finder"></a><br><b><a href="05-multimodal/style-finder/">Style Finder</a></b><br><sub>Find clothes with a photo or with words</sub></td>
  </tr>
  <tr>
    <td width="33%" align="center" valign="top"><a href="06-ai-agents/sql-agent/"><img src="assets/gallery/sql-agent.png" alt="Screenshot of SQL Agent"></a><br><b><a href="06-ai-agents/sql-agent/">SQL Agent</a></b><br><sub>Ask a database in plain English</sub></td>
    <td width="33%" align="center" valign="top"><a href="06-ai-agents/chart-agent/"><img src="assets/gallery/chart-agent.png" alt="Screenshot of Chart Agent"></a><br><b><a href="06-ai-agents/chart-agent/">Chart Agent</a></b><br><sub>Ask for a chart of your own table</sub></td>
    <td width="33%" align="center" valign="top"><a href="07-langgraph/docchat/"><img src="assets/gallery/docchat.png" alt="Screenshot of DocChat"></a><br><b><a href="07-langgraph/docchat/">DocChat</a></b><br><sub>Get answers with sources, checked line by line</sub></td>
  </tr>
  <tr>
    <td width="33%" align="center" valign="top"><a href="08-multi-agent/menu-planner/"><img src="assets/gallery/menu-planner.png" alt="Screenshot of Canteen Menu Planner"></a><br><b><a href="08-multi-agent/menu-planner/">Canteen Menu Planner</a></b><br><sub>Let a team of agents plan a week of menus</sub></td>
    <td width="33%" align="center" valign="top"><a href="09-mcp/brightleaf-mcp/"><img src="assets/gallery/brightleaf-mcp.png" alt="Screenshot of Brightleaf MCP Server"></a><br><b><a href="09-mcp/brightleaf-mcp/">Brightleaf MCP Server</a></b><br><sub>Give an agent tools, and approve what it writes</sub></td>
    <td width="33%" align="center" valign="top"><a href="10-production/brightleaf-api/"><img src="assets/gallery/brightleaf-api.png" alt="Screenshot of Brightleaf API"></a><br><b><a href="10-production/brightleaf-api/">Brightleaf API</a></b><br><sub>Run a service with checks, traces, and tests</sub></td>
  </tr>
</table>

Most examples use **Brightleaf**, a made-up company with a handbook, a canteen, and a few employees. The same
documents come back in every stage, so you can see how each new idea changes the result.

## What you will find out

The notebooks do not only show code, they test ideas. Four examples:

<table>
  <tr>
    <td width="50%" valign="top"><a href="04-advanced-retrieval/03_retrieval_evaluation.ipynb"><img src="04-advanced-retrieval/assets/quality_vs_time.png" alt="Chart: quality against time for six ways to search"></a><br><b>Does a slower search find more?</b><br>Hybrid search puts the right text first for 94% of the questions. The slow way with a model finds a little more, but takes seconds. (Stage 4)</td>
    <td width="50%" valign="top"><a href="06-ai-agents/01_tool_calling.ipynb"><img src="06-ai-agents/assets/tools_help.png" alt="Chart: right answers and time, with and without a tool"></a><br><b>Can a small model calculate?</b><br>Alone, it gets none of five multiplications right. With a tool, it gets all five, and it is faster. (Stage 6)</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="10-production/05_serving.ipynb"><img src="10-production/assets/prompt_order.png" alt="Chart: time to read a prompt, with the question first and with the document first"></a><br><b>Does the order in a prompt matter?</b><br>The same words are read in 1.5 seconds or in 0.1 seconds. The part that never changes must come first. (Stage 10)</td>
    <td width="50%" valign="top"><a href="10-production/04_fine_tuning.ipynb"><img src="10-production/assets/tuning_result.png" alt="Chart: right answers of a small model before and after training, and of two other ways"></a><br><b>Is it worth training a model?</b><br>Training lifts a tiny model from 0% to about 80%. A much simpler way reaches 88%. (Stage 10)</td>
  </tr>
</table>

## How a notebook works

Every notebook has the same parts, so you always know where you are. It starts with what you will learn. Short
sections follow, with code and results. It ends with a summary and a link to the next step. Look for these signs:

| Sign | Meaning |
| :---: | --- |
| 📖 | A new term and what it means |
| 🔎 | What to notice in the result above |
| 💡 | A tip or a rule of thumb |
| ⚠️ | Something that goes wrong easily |
| 📌 | The one thing to remember |

The diagrams use one color for one kind of thing, everywhere:

![The colors of the diagrams: input, model, code, data, result, person, problem, and everything else](assets/diagram_colors.svg)

> 💡 **How to get the most out of it:** Run a cell, change one thing, and run it again. Before you look at the
> result, guess what will happen. When you finish a stage, build its project with your own data.

## What your computer needs

|  | For most stages | For everything |
| --- | --- | --- |
| **Memory** | 16 GB | 32 GB |
| **Free disk space** | about 20 GB | about 65 GB |

Each stage page lists the models it needs, so you can download them when you get there.

<details>
<summary><b>Show all models and their sizes</b></summary>

| Model | Size | Used for |
| --- | ---: | --- |
| `gpt-oss:20b` | 13 GB | the main chat model, in all stages |
| `nomic-embed-text` | 0.3 GB | texts to vectors, in Stages 2, 3, 4, 7, and 10 |
| `qwen3:1.7b` | 1.4 GB | a small model for comparisons, in Stages 1, 6, and 10 |
| `gemma4:e4b` | 9.5 GB | images and speech, in Stage 5 |
| `phonon:en` | 0.1 GB | reads texts aloud, in Stage 5 |
| `embeddinggemma-2:740m` | 1.3 GB | texts and images to vectors, in Stage 5 |
| `qwen3.8:27b` | 18 GB | a bigger vision model, optional, in Stage 5 |
| FLUX.2 klein 4B | 16 GB | draws images, in Stage 5 (from Hugging Face) |

</details>

## Questions and answers

<details>
<summary><b>My computer has less than 16 GB of memory. What can I do?</b></summary>

Read the notebooks on GitHub, or use a smaller model. Run `ollama pull qwen3:4b-instruct` (about 2.5 GB),
and write `CHAT_MODEL=qwen3:4b-instruct` into a file named `.env` in the main folder (see
[`.env.example`](.env.example)). Some answers will be weaker than in the notebooks.

</details>

<details>
<summary><b>I see "Cannot reach Ollama" or "The model is not downloaded".</b></summary>

Start the Ollama app, or run `ollama serve` in a second terminal. `ollama list` shows the models that you
have. Download a missing one with `ollama pull` and its name.

</details>

<details>
<summary><b>My results are different from the ones in the notebook. Is something wrong?</b></summary>

Probably not. A model does not always write the same answer, and a new version of Ollama can change it too. The
times also depend on your computer: ours has an Apple M1 Max chip and 32 GB of memory. The texts say when a
result changes from run to run.

</details>

<details>
<summary><b>Does it run on Windows and Linux?</b></summary>

The notebooks were written and run on macOS, and the tests of every app also run on Linux for each change. We
did not test Windows. uv and Ollama support it, so most parts should work there too.

</details>

<details>
<summary><b>Can I install only a part of it?</b></summary>

Yes. The stages build on each other, so name a stage together with the ones before it:

```bash
uv sync --no-default-groups --group dev --group stage-01 --group stage-02
```

</details>

<details>
<summary><b>I do not understand a word. Where can I look it up?</b></summary>

Each stage page ends with a list of **key terms** in simple words, and says which notebook explains them.

</details>

## For contributors

Found a mistake, or a text that is hard to understand?
[Open an issue](https://github.com/bunyamin-polat/rag-agentic-ai-roadmap/issues): that helps the next reader.
For a pull request, read the [style guide](STYLE_GUIDE.md) first, and run the same checks as
[our CI](.github/workflows/ci.yml):

```bash
uv run ruff check .           # style and docstrings, also in notebooks
uv run ruff format --check .  # formatting
uv run pytest                 # tests of the shared code
uv run pytest 01-llm-foundations/message-analyzer   # tests of one app: one command for each
```

<details>
<summary><b>How the repository is organized</b></summary>

```text
rag-agentic-ai-roadmap/
├── 01-llm-foundations/ ... 10-production/   # one folder for each stage
│   ├── README.md          # goals, contents, sample data, results, key terms
│   ├── 01_....ipynb       # the notebooks, in order
│   ├── assets/            # diagrams and charts
│   ├── data/              # made-up sample data (some stages)
│   └── <project>/         # an app with its own README and tests
├── src/roadmap/           # shared code: models, loaders, speech and images, chart style
├── tests/                 # tests of the shared code
└── STYLE_GUIDE.md         # how texts, diagrams, charts, and code look here
```

The shared code keeps the notebooks short:

```python
from roadmap import ask, get_chat_model, get_embeddings
from roadmap.loaders import load_directory

answer = ask("Explain RAG in one sentence.")  # a question and its answer, as text
model = get_chat_model()  # the chat model, for LangChain
embeddings = get_embeddings()  # the model that turns texts into vectors
documents = load_directory("02-rag-fundamentals/data")  # .txt, .md, .pdf, and .html files
```

</details>

## License

The code, the notebooks, and the texts are under the [MIT License](LICENSE). Outside sources keep their own
licenses: SQuAD (CC BY-SA 4.0), which Stages 3 and 4 download when you run them, and the video in the YouTube
Q&A screenshot (CC BY, see its [page](04-advanced-retrieval/youtube-qa/README.md#credits)).
