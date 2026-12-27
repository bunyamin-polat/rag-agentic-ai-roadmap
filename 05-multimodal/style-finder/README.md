![Stage 5: Multimodal](../assets/banner.svg)

<sub>[Roadmap](../../README.md) › [Stage 5 — Multimodal](../README.md) › Style Finder</sub>

# Style Finder

**Stage 5 project.** Find clothes in a shop's catalog by photo, by words, or both: "this dress",
"a scarf in the same color", "shoes for a wedding". A category and a price limit narrow the
search. A vision model then recommends the best matches, with their prices. This is
**multimodal RAG**: the search finds the products, and the model only explains them.

![Style finder screenshot](assets/screenshot.png)

## How it works

![A photo and words are scored against the catalog, filtered, and explained by the vision model](assets/how_it_works.svg)

1. **Catalog.** The made-up catalog from Notebook 4: 30 products, each with a photo drawn by
   FLUX.2 klein. `embeddinggemma-2` turns every photo into a vector once. The vectors are saved
   in `.cache/`, keyed by the embedding model and the catalog photos.
2. **Score.** Your photo and your words are compared with all catalog photos. A text-image
   score and an image-image score are on different scales (Notebook 4). So with both, each list
   of scores becomes **z-scores** first: how many standard deviations a score lies above the
   average of its list. Then the two are added.
3. **Filter.** A category and a price limit are exact rules: they remove products before the
   best four are picked.
4. **Answer.** `gemma4:e4b` gets your photo and the name, color, material, and price of the four
   matches. The prompt allows only those products and their prices from the list.

## How it does

On our machine, the catalog takes about 6 seconds to embed the first time, and then loads from
the cache. A search takes well under a second, and the recommendation 1 to 2 seconds (about 8
when the model has to load first).

**A photo and words together.** Notebook 4 put both into one input, and the photo won: the red
dress photo with "the same color, but a scarf" still returned the dress first. Adding z-scores
works better:

| Photo | Words | First result |
| --- | --- | --- |
| red dress | a scarf | the red knitted scarf |
| leather jacket | trousers | the black tailored trousers |
| white sneakers | boots | the brown ankle boots |
| grey sweater | a dress | the sweater itself, then the green knitted sweater dress |
| red dress | shoes | the red dress itself; running shoes second |
| yellow raincoat | something for the beach | the raincoat itself; the beach tote second |

When the words name a product type, a category filter is the safe way. The five examples in the
app ran twice each, with the same answers both times, and every price came from the list.

## What made it work

| Problem | Fix |
| --- | --- |
| Photo and words in one embedding input: the photo wins (Notebook 4). | Score both on their own, turn each list into z-scores, and add them. |
| Scores of the two kinds are on different scales (Notebook 4). | Z-scores put both lists on the same scale before they are added. |
| With a category filter and no words, the model compared trousers with a jacket photo and said nothing matched. | Without words, the wish becomes "products of the category 'trousers' that go well with the item in the photo". |
| A recommendation named a product without its price. | An example of the format in the prompt: "Linen summer dress ($59)". |
| "If the customer sent a photo, say what it shows": without a photo, the model described one that did not exist. | That rule goes into the prompt only when there is a photo. |

## From the notebooks

| Notebook | Used here for |
| --- | --- |
| [Stage 5 · 4 · Multimodal embeddings](../04_multimodal_embeddings.ipynb) | the catalog, image and text search, score scales, filters |
| [Stage 5 · 2 · Vision](../02_vision.ipynb) | a photo in a chat message |
| [Stage 3 · 2 · ChromaDB basics](../../03-vector-databases/02_chromadb_basics.ipynb) | metadata filters for exact rules |

## Run it

```bash
ollama pull embeddinggemma-2:740m
ollama pull gemma4:e4b
uv run python 05-multimodal/style-finder/app.py
```

Open <http://127.0.0.1:7867>. Pick an example, or add your own photo or words, and press
**Find**. Use `PORT=8000` to change the port.

**Limits.** The catalog has 30 products, so a search always returns something, even when
nothing fits well: the answer then says so. The words describe what you want; they are not
parsed, so write prices and categories into the filters. Your photo stays on your computer.

## Project structure

```text
style-finder/
├── finder.py    # catalog, cached photo vectors, z-score ranking, filters, the prompt (no UI)
├── app.py       # the Gradio page and its event handler
├── assets/      # the screenshot and the diagram
└── tests/       # a small fake catalog, fake embeddings, and a fake client: no Ollama needed
```

The catalog is [`../data/catalog/`](../data/catalog/); the example photos are in
[`../data/images/`](../data/images/).

## Tests

```bash
uv run pytest 05-multimodal/style-finder
```

The tests run without Ollama. They check:

- reading the catalog, and photos that are shrunk and turned upright,
- z-scores, ranking with one or two queries, and the category and price filters,
- the prompt: the product lines, the wish for a category, and the photo rule only with a photo,
- the cache file, keyed by the model and the photos (a new price keeps it),
- the Gradio handler: no input, words, a photo, filters that leave nothing, an unreadable photo,
  and a missing model.
