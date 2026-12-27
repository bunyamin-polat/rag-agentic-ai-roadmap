![Stage 1: LLM Foundations](assets/banner.svg)

<sub>[Roadmap](../README.md) › Stage 1</sub>

# Stage 1 — LLM Foundations

Learn how to work with a large language model (LLM) from code. You will see how it reads text
and how to write prompts that work. Then you build chains and agents with LangChain, and turn
the model's answers into data that an app can use. At the end, you open a small model and look inside.

![The path of Stage 1: four notebooks, then the Message Analyzer project](assets/stage_map.svg)

## What you will learn

- How a chat model reads **tokens** and picks the next word, and what **temperature**,
  **top-k**, and **top-p** change.
- The main prompting techniques: **zero-shot**, **few-shot**, **chain-of-thought**,
  **self-consistency**, and **role prompting**.
- How to reuse prompts with **templates**.
- How to get **structured output** (JSON that follows a schema) instead of free text.
- How LangChain connects models, prompts, and parsers into **chains**.
- How to give an assistant **memory**, let it call **tools**, and build an **agent**.
- What happens **inside a model**: attention, training, and why smaller numbers make it faster.

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [Prompt engineering](01_prompt_engineering.ipynb) | ✅ Ready |
| 2 | Notebook | [LangChain basics](02_langchain_basics.ipynb): models, templates, chains, output parsers | ✅ Ready |
| 3 | Notebook | [Memory, tools, and agents](03_memory_tools_agents.ipynb): chat history, tool calling, your first agent | ✅ Ready |
| 4 | Notebook | [Inside a language model](04_inside_a_language_model.ipynb): attention, the cache, training, quantization, on a very small open model | ✅ Ready |
| – | Project | [Message Analyzer](message-analyzer/): a Flask app with structured output | ✅ Ready |

Work through the notebooks in order. Build the project after Notebook 2, which covers the
structured output the app uses. Notebook 4 is for the curious: you can build every app of this roadmap
without it.

## Before you start

```bash
ollama pull gpt-oss:20b   # main model
ollama pull qwen3:1.7b    # small model for some examples
uv sync                   # run in the repo root
```

Notebook 1 also downloads the `gpt-oss` tokenizer (about 28 MB) from Hugging Face the first time it
runs. Notebook 4 downloads two small models (about 270 MB each). No account is needed. Open a notebook and select the `.venv` Python kernel. See the
[main README](../README.md) for the full setup.

## The core idea in one picture

An LLM writes **one token at a time**. It scores all possible next tokens, picks one, adds it
to the text, and repeats. Every prompting technique in this stage is a way to steer that loop.

![The model scores all tokens, picks one, adds it to the text, and repeats](assets/next_token_loop.svg)

## What the notebooks show

![Three bar charts: at a low temperature one word gets 96%, at a high one the words share the probability](assets/temperature.png)

Notebook 1 turns the model's scores for the next word into probabilities. At temperature 0.3,
"mat" gets 96% of the probability. At 2.0 it gets only 34%, and even "moon" gets 3%: higher
temperatures give unlikely words a chance.

![Bar chart: in one attention head, the word "it" gives 75 percent of its attention to the word "animal"](assets/attention.png)

Notebook 4 opens a very small model. In "The animal did not cross the street because it was too tired", one of
its 270 attention heads connects "it" with "animal". Nobody wrote a rule for that.

![Bar chart: with 8, 6, and 4 bits, the small model stays usable, and with 3 bits it breaks](assets/quantization.png)

The same notebook stores the numbers of this model with fewer and fewer bits. With 8 bits, almost nothing
changes. With 4 bits, the model needs a quarter of the memory and gets a little worse. With 3 bits, it
breaks.

## Key terms

The notebook in brackets is where each term is explained in detail.

### Models and tokens

| Term | Meaning |
| --- | --- |
| **LLM** | A large language model: a neural network trained on huge amounts of text to predict the next token. |
| **Prompt** | The text you send to the model: instructions, data, and examples. (NB 1) |
| **Token** | A small piece of text (a word, part of a word, a digit, or a symbol). Each token has a number, its **id**. Models read and write tokens. (NB 1) |
| **Tokenizer** | The tool that splits text into tokens and turns them into ids. Each model family has its own. (NB 1) |
| **Context window** | The most tokens (prompt + answer) a model can handle at once. (NB 1) |
| **Max tokens** | The most tokens the model may write in one answer. For reasoning models, the thinking counts too. (NB 1) |
| **Sampling** | Picking the next token at random, where likely tokens have a better chance. This is how models usually write. (NB 1) |
| **Logit** | The raw score a model gives each possible next token. It can be any number, also below zero. (NB 1) |
| **Softmax** | Turns scores into probabilities that add up to 1; a higher score always gets a higher probability. (NB 1) |
| **Temperature** | How random the next-token pick is. Low = stable answers, high = varied answers. It divides the scores before softmax. (NB 1) |
| **Top-k** | Only the `k` most likely tokens can be picked, for example the top 40. (NB 1) In RAG, "top-k" has a second meaning: how many document pieces a search returns (Stage 2). |
| **Top-p** | Only the most likely tokens, up to a total probability `p`, can be picked. (NB 1) |
| **Greedy decoding** | Always taking the single most likely token, with no randomness. Temperature 0 or `top_k=1` does this. (NB 1) |
| **Seed** | A starting number for the random choices. The same seed and settings give the same answer again. (NB 1) |
| **Reasoning model** | A model that writes out its reasoning ("thinking") before the final answer, such as `gpt-oss`. Ollama returns the thinking apart from the answer. (NB 1) |
| **Hallucination** | When a model states something false or made up as if it were true, such as an invented phone number. (NB 2) |

### Inside a model

| Term | Meaning |
| --- | --- |
| **Parameters** | The numbers that a model learned in its training, also called weights. "20b" means about 20 billion. (NB 4) |
| **Transformer** | The kind of network behind almost all language models: many equal layers of attention and small networks. (NB 4) |
| **Attention** | A way for a token to collect information from the tokens before it. (NB 4) |
| **KV cache** | The memory in which a model keeps its work on earlier tokens, so each new token is fast. (NB 4) |
| **Pretraining** | The first and longest training: guess the next token in a huge amount of text. The result is a base model. (NB 4) |
| **Instruction tuning** | A second training with questions and good answers. The result is an instruct or chat model. (NB 4) |
| **Preference tuning** | A training with better and worse answers, so the model writes more of the better kind. RLHF is one method. (NB 4) |
| **Chat template** | The special tokens that turn a list of messages into one text for the model. (NB 4) |
| **Knowledge cutoff** | The date after which a model has seen no texts. (NB 4) |
| **Quantization** | Storing the parameters with fewer bits, so a model needs less memory and runs faster. (NB 4) |
| **Perplexity** | How unsure a model is about the next token of a real text. Lower is better. (NB 4) |

### Prompting

| Term | Meaning |
| --- | --- |
| **Prompt engineering** | Writing prompts so that the model gives useful answers, in the format you need, every time. (NB 1) |
| **Message roles** | A chat prompt is a list of messages. `system` sets the rules, `user` asks, `assistant` holds the model's earlier answers. (NB 1) |
| **System message** | Instructions for the whole conversation, such as a role or rules. (NB 1) |
| **Zero-shot / one-shot / few-shot** | A prompt with no example / one example / a few examples of the task. (NB 1) |
| **In-context learning** | The model learns a task from examples in the prompt, without any extra training. (NB 1) |
| **Chain-of-thought** | Asking the model to write its steps before the final answer. (NB 1) |
| **Self-consistency** | Asking the same question several times and taking the most common answer. (NB 1) |
| **Role prompting** | Giving the model a role ("You are a teacher for children") to set its tone and depth. (NB 1) |
| **Prompt template** | A prompt with named blanks that you fill for each request. (NB 1, NB 2) |
| **Grounding** | Telling the model to answer only from the text you give it, and to say "I don't know" otherwise. This is the base of RAG. (NB 1) |
| **Structured output** | Model output that must follow a schema, so code can use it as data. (NB 2, project) |
| **JSON schema** | A description of the fields, types, and allowed values that JSON data must have. Pydantic can build one from a Python class. (NB 2, project) |

### LangChain

| Term | Meaning |
| --- | --- |
| **LangChain** | A Python library with building blocks for LLM apps: chat models, prompt templates, parsers, chains, and agents. (NB 2) |
| **Runnable** | Any LangChain building block. Every runnable can be run with `invoke`, `batch`, or `stream`. (NB 2) |
| **Streaming** | Getting the answer piece by piece while the model writes it, so a chat app can show it live. (NB 2) |
| **Chain** | A pipeline of steps (prompt → model → parser) where each output feeds the next step. (NB 2) |
| **LCEL** | LangChain Expression Language: building chains by connecting runnables with the `\|` sign. (NB 2) |
| **Output parser** | Turns the model's text into Python data, such as a string, a list, or a dictionary. (NB 2) |
| **Sequential chain** | Steps that run one after another. Each step adds its result to the data and keeps what was already there (`RunnablePassthrough.assign`). (NB 2) |
| **Parallel chain** | Independent steps that get the same input and run side by side. The result is one dictionary with a key for each step (`RunnableParallel`, or a plain `{...}` dictionary inside a chain). (NB 2) |

### Memory, tools, and agents

| Term | Meaning |
| --- | --- |
| **Memory** | The conversation that the app keeps and sends again, because the model forgets between calls. (NB 3) |
| **Trimmed / summary memory** | Two ways to keep memory short: send only the last messages, or a summary of older messages plus the last ones. (NB 3) |
| **Tool** | A Python function that the model can ask your code to run. (NB 3) |
| **Tool call** | The model's request to run a tool: the tool's name and its arguments. Your code runs the tool and sends the result back. (NB 3) |
| **Agent** | A model that works in a loop: think, call a tool, read the result, repeat until it can answer. (NB 3) |
| **ReAct** | Short for "reason + act": the think → act → observe loop that agents follow. (NB 3) |
| **Checkpointer / thread** | A checkpointer saves an agent's conversation. Each thread is one separate conversation. (NB 3) |
| **Step limit** | The most steps an agent may take before it stops, so it cannot loop forever (`recursion_limit`). (NB 3) |

## Next

➡️ [Stage 2 — RAG fundamentals](../02-rag-fundamentals/): give the model your own documents to
answer from.
