![Stage 5: Multimodal](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 5 — Multimodal](../README.md) › Meeting Assistant</sub>

# Meeting Assistant

**Stage 5 project.** Upload or record a meeting. The app writes down what was said, and then
the minutes: a short summary, the decisions, the open questions, and who does what by when. You
can download the minutes as a Markdown file and the tasks as a CSV file. Everything runs on your
computer with Ollama.

![Meeting assistant screenshot](assets/screenshot.png)

## How it works

![A recording is transcribed, checked by you, turned into minutes, and saved as two files](assets/how_it_works.svg)

1. **Recording.** Upload a WAV file, or record in the browser. Add the names that the model
   cannot know: people, products, places.
2. **Listen.** `gemma4:e4b` writes down the words. With names, the app sends the recording in
   pieces of up to a minute and puts the names into the model's instructions. Without names,
   Ollama's transcription endpoint takes the whole recording at once.
3. **Check.** The transcript appears in a text box. Fix a misheard name there before the
   minutes, or paste a transcript from another tool.
4. **Minutes.** `gpt-oss:20b` fills a fixed form with **structured output**: a summary, the
   decisions, the open questions, and the tasks, each with an owner and a deadline. The prompt
   has rules for the hard parts: who is speaking, what counts as a promise, and how to write a
   deadline.
5. **Download.** `minutes.md` holds the whole minutes, and `tasks.csv` the tasks, ready for a
   spreadsheet or a task tracker.

## How it does

The sample meeting is the made-up Brightleaf planning meeting from Notebook 1 (75 seconds, four
people, seven tasks). The **Use the sample meeting** button lets `phonon` read it aloud once and
keeps the recording. On our machine:

| Step | Time |
| --- | --- |
| Transcribe 75 s of speech, in 2 pieces | about 10 s |
| Write the minutes | about 25 to 32 s |

With the final prompt, all seven tasks came out with the right owner in 10 of 10 runs. The runs used
four versions of the transcript, one of them with a misheard name. The deadlines appear as said
("Wednesday", "4th of March"), and a task without one says "not said".

## What made it work

| Problem | Fix |
| --- | --- |
| The transcript has no speaker names, so an early prompt gave the release notes to Mia, who had only asked about them (Notebook 1). | A rule: after a question to a person, the next sentences are that person's answer; "Jonas here" means Jonas speaks. |
| "Every promise is a task" missed "I'll ask the store team" or "Yes, if ..." in 2 of 5 runs. | List what a promise looks like: "I will", "I'll", "I can", and a yes to a request. Later, one run still missed the "Yes, if ...", so the rule now names a yes with a condition too. |
| A promise right after an open question ("... on the same day? I'll ask the store team") went into the open question, not into the tasks. | "When someone promises to find the answer to an open question, list that promise as a task too." |
| The summary repeated the rules of the prompt, and once called the open question decided. | The rule goes into the prompt, not only into the field description: "two short sentences ... An open question is not a decision." |
| Misheard names, such as "Project Go" for "Brightleaf Go", end up in the minutes (Notebook 1). | Names go into the transcription instructions, and you can fix the transcript before the minutes. |
| Chat with audio stops after about two and a half minutes, without an error (Notebook 1). | Pieces of up to a minute, each cut at a quiet moment. |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 5 · 1 · Speech](../01_speech.ipynb) | transcription, names in the instructions, pieces of a minute, the minutes form |
| [Stage 1 · 2 · LangChain basics](../../01-llm-foundations/02_langchain_basics.ipynb) | structured output with a Pydantic model |

## Run it

```bash
ollama pull gemma4:e4b
ollama pull phonon:en      # only for the sample meeting
ollama pull gpt-oss:20b
uv run python 05-multimodal/meeting-assistant/app.py
```

Open <http://127.0.0.1:7865>. Press **Use the sample meeting**, then **1. Transcribe** and
**2. Write the minutes**. Use `PORT=8000` to change the port.

**Limits.** Gradio needs `ffmpeg` to read MP3, M4A, and other formats; a WAV file always works.
The model does not tell voices apart, so the minutes find the speakers from what is said: it
helps when people say names ("Priya, can you ...", "Tom here"). One request holds up to 20,000
words of transcript, about two hours of speech. Ask everyone before you record a meeting; the
recording stays on your computer.

## Project structure

```text
meeting-assistant/
├── meeting.py    # transcription in pieces, the minutes form and prompt, Markdown and CSV (no UI)
├── app.py        # the Gradio page and its event handlers
├── assets/       # the screenshot and the diagram
└── tests/        # a fake chat model and silent recordings: no Ollama needed
```

The sample meeting is [`../data/brightleaf_meeting.txt`](../data/brightleaf_meeting.txt). Its
recording is saved in `.cache/` the first time you use it.

## Tests

```bash
uv run pytest 05-multimodal/meeting-assistant
```

The tests run without Ollama. They check:

- names from the text box, and the check for WAV files,
- one transcription call without names, and pieces with progress with names,
- the minutes prompt (rules, people, transcript), and a result as a model or a dict,
- that an empty or too long transcript never reaches the model,
- the Markdown and CSV output,
- the Gradio handlers: a missing recording, a wrong format, a missing model, other errors, and
  the sample meeting, spoken once and then reused.
