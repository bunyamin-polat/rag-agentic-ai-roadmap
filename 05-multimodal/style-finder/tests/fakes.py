"""Fakes for the tests: a small catalog, a fake embedding model, and a streaming client."""

import csv
import hashlib
from types import SimpleNamespace

import numpy as np
from PIL import Image

PRODUCTS = [  # id, name, category, color, material, price, image color
    ("D01", "Linen summer dress", "dress", "red", "linen", 59, "red"),
    ("J01", "Hooded raincoat", "jacket", "yellow", "nylon", 89, "yellow"),
    ("S04", "Oxford shoes", "shoes", "black", "leather", 149, "black"),
    ("B04", "Knitted scarf", "accessory", "red", "wool", 29, "darkred"),
]


def make_catalog(folder):
    """A catalog folder with items.csv and one small photo per product."""
    (folder / "images").mkdir(parents=True)
    with open(folder / "items.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "name", "category", "color", "material", "price", "image"])
        for item_id, name, category, color, material, price, paint in PRODUCTS:
            Image.new("RGB", (64, 64), paint).save(folder / "images" / f"{item_id}.jpg")
            writer.writerow(
                [item_id, name, category, color, material, price, f"images/{item_id}.jpg"]
            )
    return folder


class FakeEmbed:
    """Unit vectors made from the content of each input (the same every time), and a call count."""

    def __init__(self):
        self.calls: list[list] = []

    def __call__(self, inputs):
        self.calls.append(list(inputs))
        vectors = []
        for item in inputs:
            key = item.encode() if isinstance(item, str) else item["image"]
            seed = int(hashlib.sha256(key).hexdigest()[:8], 16)
            vector = np.random.default_rng(seed).standard_normal(8)
            vectors.append(list(vector / np.linalg.norm(vector)))
        return vectors


def chunk(text, done=False):
    return SimpleNamespace(message=SimpleNamespace(content=text), done=done)


class FakeClient:
    """Streams a fixed reply word by word, like `ollama.Client.chat(stream=True)`."""

    def __init__(self, reply="The Knitted scarf ($29) matches.", error=None):
        self.reply = reply
        self.error = error
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        words = self.reply.split(" ")
        return iter(
            [chunk(w if i == 0 else " " + w) for i, w in enumerate(words)] + [chunk("", True)]
        )
