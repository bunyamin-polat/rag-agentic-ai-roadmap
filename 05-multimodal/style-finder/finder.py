"""Find clothes in a catalog by photo, by words, or both, and explain the matches.

* **Search** (Notebook 4): `embeddinggemma-2` turns every catalog photo into a vector, once. The
  vectors are saved on disk, keyed by the model name and the catalog file.
* **A photo and words together.** Both are scored against the catalog on their own. The two
  lists of scores are on different scales: text-image scores sit lower than image-image scores
  (Notebook 4). So each list first becomes **z-scores**: how many standard deviations a score
  lies above the average. Then the two are added.
* **Filters.** A category and a price limit are exact rules, so they remove products before
  the ranking (Stage 3).
* **Answer** (multimodal RAG): `gemma4:e4b` sees the customer's photo and the catalog data of
  the matches, and recommends only those products, with their exact names and prices.

This module has no web UI code, so it can be tested without Gradio or Ollama (see tests/).
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from roadmap import get_client, get_settings
from roadmap.media import embed_media

ANY = "any"
MAX_SIDE = 1280
SYSTEM_PROMPT = (
    "You are a shop assistant in a small clothing shop. Recommend products only from the list "
    "in the message. Name each one with its price, like 'Linen summer dress ($59)', and take "
    "every price from the list, never from memory. Name the one or two best matches and say why "
    "they fit the wish. If none of the products fits, say so in one sentence. Keep the answer "
    "short."
)
PHOTO_RULE = " The customer sent a photo: start with one sentence on what it shows."


@dataclass(frozen=True)
class Product:
    """One product of the catalog."""

    id: str
    name: str
    category: str
    color: str
    material: str
    price: float
    image: Path

    def line(self) -> str:
        """One line for the prompt."""
        return f"- {self.name} ({self.id}): {self.color}, {self.material}, ${self.price:g}"


@dataclass(frozen=True)
class Match:
    """A product that a search found, with its score."""

    product: Product
    score: float


def load_catalog(folder: str | Path) -> list[Product]:
    """Read `items.csv` from the catalog folder."""
    folder = Path(folder)
    with open(folder / "items.csv", encoding="utf-8") as file:
        return [
            Product(
                row["id"],
                row["name"],
                row["category"],
                row["color"],
                row["material"],
                float(row["price"]),
                folder / row["image"],
            )
            for row in csv.DictReader(file)
        ]


def read_photo(path: str | Path, max_side: int = MAX_SIDE) -> bytes:
    """A customer's photo as JPEG bytes: turned upright and at most `max_side` pixels wide."""
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def zscores(scores: np.ndarray) -> np.ndarray:
    """How many standard deviations each score lies above the average of the list."""
    spread = scores.std()
    return (scores - scores.mean()) / spread if spread > 0 else scores * 0.0


def rank(
    products: Sequence[Product],
    vectors: np.ndarray,
    photo: np.ndarray | None = None,
    text: np.ndarray | None = None,
    category: str = ANY,
    max_price: float | None = None,
    k: int = 4,
) -> list[Match]:
    """The best k products for a photo vector, a text vector, or both, after the filters.

    With one query, the score is its cosine similarity. With both, it is the sum of the two
    z-scores, computed over the whole catalog, so that neither kind of score wins by its scale.
    """
    if photo is not None and text is not None:
        scores = zscores(vectors @ photo) + zscores(vectors @ text)
    elif photo is not None:
        scores = vectors @ photo
    elif text is not None:
        scores = vectors @ text
    else:
        raise ValueError("Give a photo vector, a text vector, or both.")
    keep = [
        i
        for i, product in enumerate(products)
        if (category == ANY or product.category == category)
        and (max_price is None or product.price <= max_price)
    ]
    best = sorted(keep, key=lambda i: -scores[i])[:k]
    return [Match(products[i], float(scores[i])) for i in best]


def default_wish(category: str = ANY) -> str:
    """The wish when the customer only sent a photo: similar items, or a category to match."""
    if category == ANY:
        return "products like the one in the photo"
    return f"products of the category '{category}' that go well with the item in the photo"


def answer_messages(
    matches: Sequence[Match], wish: str, photo: bytes | None, category: str = ANY
) -> list[dict]:
    """The messages for the vision model: the rules, the wish, the matches, and the photo."""
    products = "\n".join(match.product.line() for match in matches)
    request = (
        f"The customer's wish: {wish or default_wish(category)}\n\n"
        f"Products that the search found:\n{products}"
    )
    user: dict[str, object] = {"role": "user", "content": request}
    system = SYSTEM_PROMPT
    if photo is not None:
        user["images"] = [photo]
        system += PHOTO_RULE  # only then: without a photo, the rule made it describe one
    return [{"role": "system", "content": system}, user]


def cache_file(folder: Path, photos: Sequence[Path], model: str) -> Path:
    """A cache file name from the model name and a fingerprint of the photos, in order.

    The vectors come from the photos only, so a new price keeps the cache, and a new photo
    under the same name makes a new one.
    """
    digest = hashlib.sha256()
    for photo in photos:
        digest.update(photo.name.encode() + photo.read_bytes())
    return folder / f"{re.sub(r'[^A-Za-z0-9.-]+', '-', model)}-{digest.hexdigest()[:12]}.npy"


Embed = Callable[[Sequence], list[list[float]]]


class StyleFinder:
    """Searches the catalog and streams a recommendation. Models are created on first use."""

    def __init__(
        self,
        catalog: str | Path,
        cache: str | Path | None = None,
        embed: Embed | None = None,
        client=None,
        embed_model: str | None = None,
        vision_model: str | None = None,
    ):
        settings = get_settings()
        self.catalog = Path(catalog)
        self.cache = Path(cache) if cache else None
        self.embed_model = embed_model or settings.media_embed_model
        self.vision_model = vision_model or settings.vision_model
        self._embed = embed or (lambda inputs: embed_media(inputs, model=self.embed_model))
        self._client = client
        self.products = load_catalog(self.catalog)
        self._vectors: np.ndarray | None = None

    @property
    def client(self):
        """The Ollama client, created on first use."""
        if self._client is None:
            self._client = get_client()
        return self._client

    @property
    def vectors(self) -> np.ndarray:
        """The catalog photo vectors: from the cache file, or embedded once and saved there."""
        if self._vectors is not None:
            return self._vectors
        path = None
        if self.cache:
            photos = [product.image for product in self.products]
            path = cache_file(self.cache, photos, self.embed_model)
        if path and path.exists():
            vectors = np.load(path)
        else:
            photos = [{"image": product.image.read_bytes()} for product in self.products]
            vectors = np.array(self._embed(photos))
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, vectors)
        self._vectors = vectors
        return vectors

    def find(
        self,
        photo: bytes | None = None,
        wish: str = "",
        category: str = ANY,
        max_price: float | None = None,
        k: int = 4,
    ) -> list[Match]:
        """The best products for a photo, a wish, or both."""
        inputs: list = []
        if photo is not None:
            inputs.append({"image": photo})
        if wish.strip():
            inputs.append(wish.strip())
        if not inputs:
            raise ValueError("Add a photo or describe what you are looking for.")
        query = np.array(self._embed(inputs))
        photo_vector = query[0] if photo is not None else None
        text_vector = query[-1] if wish.strip() else None
        return rank(self.products, self.vectors, photo_vector, text_vector, category, max_price, k)

    def explain(
        self, matches: Sequence[Match], wish: str, photo: bytes | None, category: str = ANY
    ) -> Iterator[str]:
        """Stream a short recommendation about the matches."""
        stream = self.client.chat(
            model=self.vision_model,
            messages=answer_messages(matches, wish, photo, category),
            stream=True,
            think=False,
            options={"temperature": 0},
        )
        for chunk in stream:
            if chunk.message.content:
                yield chunk.message.content
