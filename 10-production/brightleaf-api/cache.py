"""A cache for finished answers: the same question gets the saved answer at once (Notebook 5).

It only accepts the same question, not a similar one. Similar questions can have different answers:
"full-time" and "part-time" are very close for an embedding model.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock


def simple(question: str) -> str:
    """The question without differences that do not matter: capitals, spaces, the last mark."""
    return " ".join(question.lower().split()).rstrip("?!. ")


@dataclass
class AnswerCache:
    """Keeps the newest answers for a limited time.

    `version` names everything else that can change an answer: the model, the prompt, and the
    documents. A new version starts with an empty cache.
    """

    version: str
    max_items: int = 500
    max_seconds: float = 24 * 3600
    clock: Callable[[], float] = time.monotonic
    _items: OrderedDict = field(default_factory=OrderedDict, repr=False)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def get(self, question: str) -> dict | None:
        """The saved answer, or None if there is none or it is too old."""
        key = (self.version, simple(question))
        with self._lock:
            saved = self._items.get(key)
            if saved is None:
                return None
            when, value = saved
            if self.clock() - when > self.max_seconds:
                del self._items[key]
                return None
            self._items.move_to_end(key)  # used again: keep it longer
            return value

    def put(self, question: str, value: dict) -> None:
        """Save an answer. When the cache is full, the one that was not used the longest goes."""
        with self._lock:
            self._items[self.version, simple(question)] = (self.clock(), value)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
