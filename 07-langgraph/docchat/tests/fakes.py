"""Fakes for the tests: embeddings from word counts, and scripted model steps. No Ollama."""

import re

from docchat import Verdict

VOCABULARY = [
    "vacation", "days", "remote", "country", "password", "help", "desk", "meal", "allowance",
    "laptop", "travel", "hotel",
]  # fmt: skip


def fake_embed(texts):
    """A vector of word counts over a small vocabulary, plus one so no vector is zero."""
    return [[re.findall(r"[a-z]+", t.lower()).count(w) for w in VOCABULARY] + [1] for t in texts]


SUPPORTED = Verdict(supported=True, problems=[])


class FakeSteps:
    """Scripted model steps that record every call."""

    def __init__(self, relevant=True, verdicts=(SUPPORTED,)):
        self.relevant = relevant
        self.verdicts = list(verdicts)
        self.calls: list[tuple] = []

    def as_dict(self):
        return {"check": self.check, "research": self.research, "verify": self.verify}

    def check(self, question, chunks):
        self.calls.append(("check", question))
        return self.relevant

    def research(self, question, chunks, problems):
        self.calls.append(("research", tuple(problems)))
        return f"Answer {len([c for c in self.calls if c[0] == 'research'])} [1]"

    def verify(self, question, chunks, answer):
        self.calls.append(("verify", answer))
        return self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
