"""Character-level vocabulary and context-window utilities for Linker.

A tiny, dependency-free character tokenizer: the vocabulary is the sorted
set of characters observed in the training text. LINKM v1 does not define a
tokenizer, so the vocabulary ships beside the model as passive metadata
(see linker.linkm) and stays small enough to reproduce by hand.
"""
from __future__ import annotations

import json


class CharVocab:
    """Bidirectional character <-> integer map over a fixed character set."""

    def __init__(self, chars):
        self.chars = list(chars)
        if not self.chars:
            raise ValueError("vocabulary needs at least one character")
        if len(set(self.chars)) != len(self.chars):
            raise ValueError("vocabulary characters must be unique")
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = list(self.chars)

    @classmethod
    def from_text(cls, text: str) -> "CharVocab":
        return cls(sorted(set(text)))

    @classmethod
    def from_dict(cls, data) -> "CharVocab":
        return cls(data["chars"])

    @property
    def size(self) -> int:
        return len(self.chars)

    def encode(self, text: str):
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(f"characters not in vocabulary: {unknown!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        out = []
        for index in ids:
            if not 0 <= index < len(self.itos):
                raise ValueError(f"token id {index} outside vocabulary")
            out.append(self.itos[index])
        return "".join(out)

    def to_dict(self):
        return {"chars": self.chars}

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def loads(cls, payload: str) -> "CharVocab":
        return cls.from_dict(json.loads(payload))


def next_char_windows(ids, context: int):
    """Yield (context_ids, next_id) sliding windows over a token sequence."""
    if context < 1:
        raise ValueError("context must be positive")
    for pos in range(len(ids) - context):
        yield list(ids[pos:pos + context]), ids[pos + context]


def one_hot_row(indices, width: int):
    """One-hot expansion of token indices into a flat row of 0.0/1.0 floats."""
    row = [0.0] * (len(indices) * width)
    for slot, index in enumerate(indices):
        if not 0 <= index < width:
            raise ValueError(f"token id {index} outside vocabulary")
        row[slot * width + index] = 1.0
    return row
