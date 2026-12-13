from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "i", "you", "my", "your", "to",
    "of", "in", "on", "for", "and", "or", "it", "can", "how", "what", "when",
    "with", "be", "we", "me", "much", "long", "there", "this", "that", "at",
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in STOPWORDS]


@dataclass
class Chunk:
    source: str   # e.g. "shipping.md › Delivery times"
    text: str


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tokens = [tokenize(c.source + " " + c.text) for c in chunks]
        self._avg_len = sum(map(len, self._tokens)) / max(len(self._tokens), 1)
        df = Counter(word for toks in self._tokens for word in set(toks))
        n = len(chunks)
        self._idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    @classmethod
    def from_folder(cls, folder: str | Path) -> "KnowledgeBase":
        chunks: list[Chunk] = []
        for path in sorted(Path(folder).glob("*.md")):
            heading, lines = None, []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("## "):
                    if heading and lines:
                        chunks.append(Chunk(f"{path.name} › {heading}", "\n".join(lines).strip()))
                    heading, lines = line[3:].strip(), []
                elif heading:
                    lines.append(line)
            if heading and lines:
                chunks.append(Chunk(f"{path.name} › {heading}", "\n".join(lines).strip()))
        return cls(chunks)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        """Return the k most relevant chunks with their BM25 score."""
        k1, b = 1.5, 0.75
        q = tokenize(query)
        scored = []
        for chunk, toks in zip(self.chunks, self._tokens):
            tf = Counter(toks)
            score = 0.0
            for word in q:
                if word not in tf:
                    continue
                freq = tf[word]
                norm = freq * (k1 + 1) / (freq + k1 * (1 - b + b * len(toks) / self._avg_len))
                score += self._idf.get(word, 0) * norm
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]
