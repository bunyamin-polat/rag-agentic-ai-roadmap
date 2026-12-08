# Stage 5 — Multimodal

Stages 1 to 4 worked with text only. This stage adds the other ways people share
information: speech and images.

- A model listens to a recording and writes down what was said.
- Another model reads text aloud.
- A vision model answers questions about a photo.
- An image model draws from a description.
- One embedding model puts texts and images into the same vector space, so a photo can be
  searched with words.

Everything runs on your computer: with Ollama, and image generation with Hugging Face
`diffusers` (Notebook 3 explains why).

![Stage 5 path](assets/stage_map.svg)

## What you will learn

- **Speech**: turn text into speech and speech into text, and measure transcription errors.
- **Vision**: send images to a model, ask about them, and get structured data out of them.
- **Image generation**: draw images from a prompt, and control them with a seed, steps, and
  size.
- **Multimodal embeddings**: search images with text and with other images.

## Contents

| # | Type | Topic | Status |
| --- | --- | --- | --- |
| 1 | Notebook | [Speech](01_speech.ipynb): text to speech, speech to text, word error rate | ✅ Ready |
| 2 | Notebook | [Vision](02_vision.ipynb): photos, image size, documents to data, chart values, counting, a bigger model | ✅ Ready |
| 3 | Notebook | Image generation: text to image | 🔜 Coming soon |
| 4 | Notebook | Multimodal embeddings: texts and images in one vector space | 🔜 Coming soon |
| – | Project | Meeting assistant: a recording becomes minutes and a task list (Gradio) | 🔜 Coming soon |
| – | Project | Image Q&A: upload an image and chat about it | 🔜 Coming soon |
| – | Project | Style finder: find similar clothes by photo (multimodal RAG) | 🔜 Coming soon |

Start with [Stage 1](../01-llm-foundations/) if chat models and prompts are new to you.

## Before you start

```bash
ollama pull gemma4:e4b       # listens and sees: speech to text, image questions
ollama pull phonon:en        # speaks: text to speech (about 100 MB)
ollama pull qwen3.8:27b      # optional (18 GB): the bigger vision model in Notebook 2
ollama pull gpt-oss:20b      # chat model from the earlier stages
uv sync                      # run in the repo root
```

Speech and transcription need Ollama 0.40.8 or newer (`ollama --version`). Later notebooks
add `x/flux2-klein` (image generation) and `embeddinggemma-2:740m` (multimodal embeddings).
Open a notebook and select the `.venv` Python kernel.

The `ollama` Python package covers chat with images, but not yet speech, transcription, or
image embeddings. The small helper [`roadmap.media`](../src/roadmap/media.py) calls those
Ollama endpoints directly over HTTP.

## Sample data

[`data/brightleaf_meeting.txt`](data/brightleaf_meeting.txt) is a made-up planning meeting at
Brightleaf, the company from the earlier stages. Notebook 1 lets `phonon` speak it, so we have a
recording whose words we know. [`data/images/`](data/images/) holds photos that an image model
drew from a description, so we know what is in them. Notebook 3 shows how. There are no
recordings or photos of real people in this stage.

## Key terms

The notebook in brackets is where each term is explained in detail.

### Speech

| Term | Meaning |
| --- | --- |
| **Sample** | One measurement of the sound: how far the air pressure is from normal at one moment. Here a whole number between -32,768 and 32,767 (16 bits). (NB 1) |
| **Sample rate** | How many samples make one second of sound, such as 24,000. (NB 1) |
| **WAV file** | A short header (sample rate, channels, bits per sample) followed by the samples, not compressed. (NB 1) |
| **Text to speech (TTS)** | A model reads text aloud and returns audio. (NB 1) |
| **Speech to text (STT)** | A model listens to audio and writes down the words. Also called transcription or speech recognition. (NB 1) |
| **Word error rate (WER)** | How many words must be changed, added, or removed to turn a transcript into the right text, divided by the number of right words. 0 is perfect. (NB 1) |
| **Normalizing** | Writing both texts the same way before comparing them: case, punctuation, and numbers ("ninth" and "9th"). (NB 1) |
| **Signal-to-noise ratio (SNR)** | How much louder the speech is than the noise, in decibels (dB). 0 dB means equally loud. (NB 1) |


### Vision

| Term | Meaning |
| --- | --- |
| **Vision model** | A model that reads images together with text and answers in text. (NB 2) |
| **Patch** | A small square of an image. The model turns patches into tokens, so a bigger image costs more tokens and time. (NB 2) |
| **Document to data** | Reading a scan or photo of a document into fields with structured output (`format=` and a JSON schema), then checking the fields in code. (NB 2) |

## Next

➡️ Stage 6 — AI Agents (coming soon): tool calling, the agent loop, and agents that query data
and draw charts.
