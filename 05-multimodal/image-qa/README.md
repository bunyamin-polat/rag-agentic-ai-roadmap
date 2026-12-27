![Stage 5: Multimodal](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 5 — Multimodal](../README.md) › Image Q&A</sub>

# Image Q&A

**Stage 5 project.** Add an image and chat about it: a meal, a sign, a document, a chart, a
product. Follow-up questions need no new image. A status line under the chat shows what each
answer cost: the time, the prompt tokens, and the image size. Everything runs on your computer
with Ollama.

![Image Q&A screenshot](assets/screenshot.png)

## How it works

![An image is made smaller, sent with the rules and the chat, and answered by the vision model](assets/how_it_works.svg)

1. **Image and question.** Drag an image into the box, or pick an example, and ask a question.
2. **Prepare.** The app turns phone photos upright (they store their orientation separately),
   shrinks every image to at most 1,280 pixels on its longer side, and saves it as JPEG. A
   bigger image costs more tokens and time, but small text needs pixels (Notebook 2).
3. **Messages.** The model gets the rules (the system prompt), the chat as text, and only the
   newest image. Earlier images stay in the chat for you; the model gets a short note instead.
4. **Answer.** `gemma4:e4b` streams the answer into the chat.
5. **Status.** The time, the prompt tokens (the image counts as tokens too), and the image size.

## How it does

Each question ran twice, in a fresh chat except for the follow-ups. The answers were the same
both times, except for small changes in the calorie ranges:

| Question | Image | Answer |
| --- | --- | --- |
| What is on this tray? Estimate the calories of each item. | lunch tray | All four items, then calories for each under "Estimating calories" ("a typical serving might be around 400-550 calories, depending on the amount of oil used") |
| Which item has the most protein? *(follow-up, no new image)* | lunch tray | "The chickpea curry likely has the most protein." |
| How much does the curry cost? | lunch tray | "... there is no price information in the image." |
| What does the sign say? | chalkboard | "TODAY: LENTIL SOUP" |
| What is the weather like outside today? | raincoat on a hook | "The image does not show the weather outside today." |
| What fruit was on the tray in the first image? *(after a second image)* | chalkboard | "A red apple": taken from the earlier answer in the chat |

An answer about a new photo took 1 to 4 seconds on our machine (about 8 when the model had to
load first). Follow-ups took under 2 seconds. The 1024 × 768 tray photo makes a prompt of about 670 tokens,
the 768 × 768 sign photo about 380.

## What made it work

| Problem | Fix |
| --- | --- |
| A vision model made up fine print that it could not read (Notebook 2). | A rule in the system prompt: "Never guess text that you cannot read clearly: say that it is too small or unclear." |
| A question about something the image does not show invites a guess. | "If the image does not show what the question asks, say so in one sentence." The price and weather questions get exactly that. |
| Calorie numbers look exact, but they are guesses. | "Numbers you estimate, such as calories or sizes, are estimates: say so." |
| Every image in the history would cost its tokens again on every turn. | Only the newest image goes to the model. Earlier ones become a note, and the chat text keeps what was said about them. |
| Phone photos often arrive sideways: the camera stores the orientation in the file instead of turning the pixels. | `ImageOps.exif_transpose` turns them upright before they are shrunk. |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 5 · 2 · Vision](../02_vision.ipynb) | images in chat messages, image size and tokens, where vision models fail |
| [Stage 5 · 3 · Image generation](../03_image_generation.ipynb) | the sample photos: FLUX.2 klein drew them, the chalkboard with the prompt from section 9 |

## Run it

```bash
ollama pull gemma4:e4b
uv run python 05-multimodal/image-qa/app.py
```

Open <http://127.0.0.1:7866>. Pick an example, or drag in your own image. To try the bigger
vision model from Notebook 2, start the app with `VISION_MODEL=qwen3.8:27b`. Use `PORT=8000` to
change the port.

**Limits.** The model sees one image per question, the newest one, so it cannot compare two
images. Counting and reading exact values from charts are weak points of vision models
(Notebook 2). Calorie numbers are rough estimates, not dietary advice. Your images stay on your
computer.

## Project structure

```text
image-qa/
├── image_chat.py   # image preparation, chat turns, messages with the newest image (no UI code)
├── app.py          # the Gradio page and its event handler
├── assets/         # the screenshot and the diagram
└── tests/          # a fake streaming Ollama client and generated images: no Ollama needed
```

The example images are in [`../data/images/`](../data/images/).

## Tests

```bash
uv run pytest 05-multimodal/image-qa
```

The tests run without Ollama. They check:

- shrinking big images, keeping small ones, and turning phone photos upright,
- a clear message for a file that is not an image,
- reading the chat that Gradio sends back, and merging an image with its question,
- that only the newest image goes to the model, with a note for earlier ones,
- the streamed answer and the status line,
- a question without an image, a missing model, and the app's own hints left out of the chat.
