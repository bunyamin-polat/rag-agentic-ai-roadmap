![Stage 4: Advanced Retrieval](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 4 — Advanced Retrieval](../README.md) › YouTube Q&A</sub>

# YouTube Q&A

**Stage 4 project.** Paste a YouTube link (or upload a transcript file) to get a summary of the
video, then chat about it. Every key point and every answer carries the time it comes from,
like [03:12], and on YouTube that time is a link that starts the video at that moment.

![YouTube Q&A screenshot](assets/screenshot.png)

## How it works

![The transcript becomes chunks and two indexes; the summary is made once; every question is rewritten, searched, and answered with times](assets/how_it_works.svg)

1. **Transcript.** `youtube-transcript-api` downloads the video's captions: no API key, and no
   video or audio download. It prefers captions written by people over automatic ones, and
   English in any variant ("en", "en-US", ...) over other languages. You can also upload a
   `.srt`, `.vtt`, or `.txt` file. Every line keeps the second it starts.
2. **Chunks and index.** The lines are joined into chunks of about 500 characters (about 30
   seconds of speech). Each chunk keeps the time of its first line and repeats the last line of
   the chunk before it. The chunks go into a vector index and a BM25 index, once per video.
3. **Summary.** The model reads the transcript with a time at the start of every chunk. A short
   transcript is summarized in one call. A long one does not fit into the model's context
   window. So it is cut into parts of up to 12,000 characters. The model writes notes on each
   part, then combines the notes into one summary. This is called **map-reduce**: map (notes
   per part), then reduce (one summary from all notes).
4. **Chat.** For every question, **hybrid search** (vector + BM25, merged with reciprocal rank
   fusion) takes the top 10 of each list and keeps the 4 best chunks. A follow-up question
   ("Why is it needed?") is first rewritten into a standalone one ("Why is DNS needed?"). The
   previous question is searched too (2 more chunks), so the chunks behind the last answer stay
   in the prompt. The model gets the summary and the chunks with their times. The answer streams
   into the chat, followed by a closed **🎬 Parts of the video used** box.

## How it does

On our machine, with "How the Internet Really Works" (13:18 minutes, automatic captions, 376
lines, 30 chunks):

| Step | Time |
| --- | --- |
| Download the captions and build both indexes | about 3 s |
| Summary: notes on 2 parts, then combine | about 30 s |
| One answer | about 3 to 4 s |

The made-up talk in [`data/`](data/) (about four and a half minutes) is short enough for one
summary call: about 20 seconds.

Questions the video does not cover ("Who invented the internet?", "How do satellites deliver
internet?") get exactly "The video does not say.", the same in repeated runs. Overview
questions ("What is the video about?") work too, because the summary is part of every answer
prompt: such a question names no topic that a search could find.

## What made it work

| Problem | Fix |
| --- | --- |
| Some videos have only "en-US" captions, and a request for "en" found nothing. | List all captions and compare only the language part before the "-". |
| Automatic captions **roll**: every cue repeats the line before it, so a downloaded `.vtt` file had each line twice. | Keep only the words a cue adds to the one before it (an overlap counts from three words). |
| In YouTube's `.vtt` files some cues start with a line that holds only a space, and all times came out one cue late. | A cue ends at the first blank line *after* its text. A caption file and the API now give the same 376 lines with the same times. |
| A wrong time makes a link jump to the wrong moment. | Every chunk in the prompt starts with its time, and the prompt says: take every time from the text, never make one up. |
| A follow-up such as "Why is it needed?" has nothing to search for. | The rewrite rule from Stage 2, with an example: "wherever it says 'it' ... name the thing itself". |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 4 · 2 · Keyword search, hybrid search, and reranking](../02_llamaindex_retrievers.ipynb) | BM25, `QueryFusionRetriever` with reciprocal rank fusion |
| [Stage 4 · 3 · Measuring retrieval](../03_retrieval_evaluation.ipynb) | why hybrid search: the best first stage on both tests. Each reranker helped on only one of the two datasets, so the app stays without one; measure on your own videos before you add it |
| [Stage 2 · 3 · Conversational RAG](../../02-rag-fundamentals/03_conversational_rag.ipynb) | rewriting follow-up questions with structured output |
| [Stage 2 · 2 · Loaders and chunking](../../02-rag-fundamentals/02_loaders_and_chunking.ipynb) | chunk size and overlap |

## Run it

```bash
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
uv run python 04-advanced-retrieval/youtube-qa/app.py
```

Open <http://127.0.0.1:7864>. Paste a link to a video with captions and press **Load**, or open
the **Transcript file** tab and upload
[`data/brightleaf_it_onboarding.vtt`](data/brightleaf_it_onboarding.vtt), a made-up talk. Use
`PORT=8000` to change the port.

**If YouTube blocks the request** (this happens on cloud servers), download the captions as a
file and upload it:

```bash
uvx yt-dlp --skip-download --write-auto-subs --sub-langs en --sub-format vtt -o talk "<video link>"
```

**Limits.** The app needs captions; a video without them cannot be loaded (Stage 5 turns speech
into text). A time points to the start of a chunk, so the moment itself can be up to half a
minute later. Videos stay in memory until the app stops.

## Project structure

```text
youtube-qa/
├── data/            # a made-up talk as a .vtt file, for trying the app without YouTube
├── transcript.py    # YouTube links, captions, .srt/.vtt/.txt files, chunks with times
├── video_chat.py    # index, map-reduce summary, rewrite, hybrid search, answers (no UI code)
├── app.py           # the Gradio page and its event handlers
└── tests/           # a scripted fake model, mock embeddings, and a fake YouTube: no network
```

## Tests

```bash
uv run pytest 04-advanced-retrieval/youtube-qa
```

The tests run without Ollama or the internet. They check:

- every form of YouTube link, and the choice of captions,
- reading `.srt`, `.vtt` (also YouTube's rolling captions), and `.txt` files, with and without
  times,
- error messages, chunks, and their times,
- the one-call and the part-by-part summary,
- hybrid search with more candidates than it keeps, and a rewritten follow-up,
- the answer prompt, the time links, and the Gradio handlers.

## Credits

The screenshot shows
["How the Internet Really Works: From Wi-Fi to Websites Explained"](https://www.youtube.com/watch?v=O1kyPh1HyHI)
by The Explainer Office, licensed under Creative Commons Attribution (CC BY). The summary and
the answers in it were written by the app. The talk in `data/` is made up, like Brightleaf.
