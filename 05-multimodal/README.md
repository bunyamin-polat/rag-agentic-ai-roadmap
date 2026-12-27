![Stage 5: Multimodal](assets/banner.svg)

<sub>[Roadmap](../README.md) › Stage 5</sub>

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

![The path of Stage 5: four notebooks, then three projects](assets/stage_map.svg)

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
| 3 | Notebook | [Image generation](03_image_generation.ipynb): seed, steps, size, prompts, editing, checking with a vision model | ✅ Ready |
| 4 | Notebook | [Multimodal embeddings](04_multimodal_embeddings.ipynb): search photos with words and with photos, score ranges, filters, captions | ✅ Ready |
| – | Project | [Meeting Assistant](meeting-assistant/): a recording becomes minutes and a task list (Gradio) | ✅ Ready |
| – | Project | [Image Q&A](image-qa/): add an image and chat about it (Gradio) | ✅ Ready |
| – | Project | [Style Finder](style-finder/): find clothes by photo, by words, or both (multimodal RAG, Gradio) | ✅ Ready |

Start with [Stage 1](../01-llm-foundations/) if chat models and prompts are new to you.

## Before you start

```bash
ollama pull gemma4:e4b       # listens and sees: speech to text, image questions
ollama pull phonon:en        # speaks: text to speech (about 100 MB)
ollama pull qwen3.8:27b      # optional (18 GB): the bigger vision model in Notebook 2
ollama pull embeddinggemma-2:740m   # texts and images to vectors (Notebook 4)
ollama pull gpt-oss:20b      # chat model from the earlier stages
uv sync                      # run in the repo root
```

Speech and transcription need Ollama 0.40.8 or newer (`ollama --version`). Open a notebook and
select the `.venv` Python kernel.

Notebook 3 draws images with Hugging Face `diffusers`, because Ollama does not run image models
at the moment. Its model, FLUX.2 klein 4B, downloads on first use (about 16 GB, no account
needed). It needs about 16 GB of free memory: GPU memory on a PC, or the shared memory of a Mac
with Apple silicon.

The `ollama` Python package covers chat with images, but not yet speech, transcription, or
image embeddings. The small helper [`roadmap.media`](../src/roadmap/media.py) calls those
Ollama endpoints directly over HTTP.

## Sample data

[`data/brightleaf_meeting.txt`](data/brightleaf_meeting.txt) is a made-up planning meeting at
Brightleaf, the company from the earlier stages. Notebook 1 lets `phonon` speak it, so we have a
recording whose words we know. [`data/images/`](data/images/) holds photos that an image model
drew from a description, so we know what is in them. Notebook 3 shows how.

[`data/catalog/`](data/catalog/) is a made-up clothing shop: 30 products in six groups, each
with a photo drawn by FLUX.2 klein. `items.csv` lists the name, category, color, material, and
price of each product, and also the prompt and the seed that drew its photo. Notebook 4 searches
it with words and with the `query_*.jpg` photos in `data/images/`, which show the same products
in other places.

There are no recordings or photos of real people in this stage.

## What the notebooks show

![The same apple drawn with 1, 2, 4, and 8 steps: blurry first, sharp from step 2 on](assets/diffusion_steps.jpg)

Notebook 3 draws one prompt with the same seed and 1, 2, 4, and 8 steps. One step gives a
blurry image, and 4 steps (the setting from the model card) a sharp one. 8 steps change only
small details, for about twice the time. The same seed repeats an image pixel for pixel, so you
can change one setting at a time and see its effect.

![Score ranges of four kinds of pairs: a text with its right product scores as high as two unrelated photos](assets/score_ranges.png)

Notebook 4 searches 30 product photos with 18 text questions: the right product comes first for
17 of them, although the catalog has no text. The chart shows why one score threshold does not
work for every query. A text question and its right product score about 0.68. Two unrelated
product photos score about as much, 0.67 on average. The reason is the modality gap: on average,
a text and an image score lower than two images that match as well.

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

### Image generation

| Term | Meaning |
| --- | --- |
| **Image generation model** | A model that draws a new image from a text description, the prompt. (NB 3) |
| **Pipeline** | In `diffusers`: a few models that work together, plus the code that connects them. (NB 3) |
| **Diffusion model** | A model that learned to remove noise from images. It draws by starting from pure noise and removing it step by step, guided by the prompt. (NB 3) |
| **Text encoder** | The language model that turns the prompt into vectors for the drawing model. (NB 3) |
| **Latent** | A small, compressed version of an image. The drawing happens on the latent, not on the pixels. (NB 3) |
| **VAE** | Variational autoencoder: its encoder turns an image into a latent, its decoder turns a latent into an image. (NB 3) |
| **Step** | One pass through the transformer that removes some of the noise. More steps cost more time. (NB 3) |
| **Seed** | The number that starts the random number generator. It picks the starting noise, so the same seed and settings repeat an image. (NB 3) |
| **Fingerprint** | A hash of all pixel values. It changes if even one pixel changes. (NB 3) |
| **Distilled model** | A model trained to copy a bigger, slower model in fewer steps. FLUX.2 klein needs 4. (NB 3) |
| **Guidance scale** | How strongly the prompt steers each step. A distilled model has it built in, so it stays at 1.0. (NB 3) |
| **Image editing** | Changing an existing image with a prompt: the prompt says what to change, and the model keeps the rest. (NB 3) |

### Multimodal embeddings

| Term | Meaning |
| --- | --- |
| **Multimodal embedding model** | An embedding model that reads more than one kind of input, such as texts and images, and puts all of them into one vector space. (NB 4) |
| **Modality gap** | Texts and images sit in two separate areas of the vector space, so on average a text and an image score lower than two texts or two images that match as well. (NB 4) |
| **hit@k** | How many test questions have a right result among the top k results (Stage 4). (NB 4) |
| **Score threshold** | A minimum score: results below it are not shown (Stage 4). One threshold does not fit text and photo queries alike. (NB 4) |
| **Metadata filter** | A rule on the data fields, such as a category or a price, applied together with the vector search (Stage 3). (NB 4) |
| **Caption** | A short text that describes an image, here written by a vision model. (NB 4) |

### Projects

| Term | Meaning |
| --- | --- |
| **Multimodal RAG** | Retrieval-augmented generation with images: a search finds products by photo or text, and a vision model answers from the photo and the data it found. (style finder) |
| **Z-score** | How many standard deviations a score lies above the average of its list. It puts scores of different kinds on one scale before they are added. (style finder) |
| **Structured output** | The model fills a fixed form (a Pydantic model) instead of free text (Stage 1). (NB 1, meeting assistant) |

## Next

➡️ [Stage 6 — AI Agents](../06-ai-agents/): tool calling, the agent loop, and agents that query data
and draw charts.
