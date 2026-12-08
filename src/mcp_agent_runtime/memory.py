"""Short-term (session) and long-term (key-value + similarity) memory."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Callable

Summarizer = Callable[[list[dict[str, Any]]], str]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _default_summarizer(messages: list[dict[str, Any]]) -> str:
    """Truncation strategy: keep a one-line head of each dropped message."""
    heads = []
    for msg in messages:
        content = str(msg.get("content", "")).replace("\n", " ")
        heads.append(f"{msg.get('role', '?')}: {content[:60]}")
    return f"[summary of {len(messages)} earlier messages] " + " | ".join(heads)


class ShortTermMemory:
    """Session message history with automatic compression.

    When the history exceeds ``max_messages`` the oldest messages are
    replaced by a single summary entry produced by ``summarizer``
    (default: truncation), keeping the most recent ``keep_recent``.
    """

    def __init__(
        self,
        max_messages: int = 20,
        keep_recent: int = 8,
        summarizer: Summarizer | None = None,
    ) -> None:
        if keep_recent < 0 or max_messages <= keep_recent:
            raise ValueError("require max_messages > keep_recent >= 0")
        self.max_messages = max_messages
        self.keep_recent = keep_recent
        self.summarizer = summarizer or _default_summarizer
        self._messages: list[dict[str, Any]] = []
        self.compressions = 0

    def add(self, role: str, content: Any) -> None:
        self._messages.append({"role": role, "content": content})
        if len(self._messages) > self.max_messages:
            self.compress()

    def compress(self) -> None:
        if len(self._messages) <= self.keep_recent:
            return
        split = len(self._messages) - self.keep_recent
        older, recent = self._messages[:split], self._messages[split:]
        summary = {"role": "summary", "content": self.summarizer(older)}
        self._messages = [summary, *recent]
        self.compressions += 1

    @property
    def messages(self) -> list[dict[str, Any]]:
        return list(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_messages": self.max_messages,
            "keep_recent": self.keep_recent,
            "compressions": self.compressions,
            "messages": list(self._messages),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], summarizer: Summarizer | None = None) -> "ShortTermMemory":
        mem = cls(max_messages=data.get("max_messages", 20),
                  keep_recent=data.get("keep_recent", 8),
                  summarizer=summarizer)
        mem._messages = list(data.get("messages", []))
        mem.compressions = data.get("compressions", 0)
        return mem


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[t] * b[t] for t in a.keys() & b.keys())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class LongTermMemory:
    """Key-value store with term-frequency cosine-similarity retrieval.

    Zero dependencies: similarity is computed over raw term-frequency
    vectors of lowercase alphanumeric tokens.
    """

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    def store(self, key: str, value: str, metadata: dict[str, Any] | None = None) -> None:
        self._store[key] = {"key": key, "value": value, "metadata": metadata or {}}

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self._store.get(key)
        return dict(entry) if entry else None

    def delete(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    def keys(self) -> list[str]:
        return list(self._store)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return up to ``top_k`` entries ranked by cosine similarity.

        Each result is ``{key, value, metadata, score}``; zero-score
        entries are excluded. Ties break by key for determinism.
        """
        query_vec = Counter(_tokenize(query))
        scored = []
        for key, entry in self._store.items():
            doc_vec = Counter(_tokenize(f"{key} {entry['value']}"))
            score = _cosine(query_vec, doc_vec)
            if score > 0:
                scored.append({**entry, "score": score})
        scored.sort(key=lambda e: (-e["score"], e["key"]))
        return scored[:top_k]

    def to_dict(self) -> dict[str, Any]:
        return {"entries": [dict(e) for e in self._store.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LongTermMemory":
        mem = cls()
        for entry in data.get("entries", []):
            mem.store(entry["key"], entry["value"], entry.get("metadata"))
        return mem

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "LongTermMemory":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
