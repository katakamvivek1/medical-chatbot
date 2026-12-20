"""
Keyword search with BM25, the ranking formula classic search engines use.

A chunk scores high when it contains the question's words, especially rare
words ("leukemia" counts for much more than "blood"), and short chunks get
a small bonus over long ones. No API calls, so it can search every chunk
of every topic in a few milliseconds.
"""

import math
import re

import numpy as np

STOP_WORDS = set(
    "a an and are as at be been but by can could do does for from had has have how i "
    "if in into is it its me my of on or our should so than that the their them then "
    "there these they this to was we were what when where which who why will with "
    "would you your about tell explain please know get".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words without stop words, with a simple plural rule.

    "What are the symptoms of Leukemias?" -> ["symptom", "leukemia"]
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = []
    for word in words:
        if word in STOP_WORDS or len(word) < 2:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        tokens.append(word)
    return tokens


class KeywordIndex:
    """BM25 over a list of texts. search() returns (text number, score) pairs."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.size = len(texts)
        lengths = np.zeros(self.size, dtype=np.float32)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for number, text in enumerate(texts):
            tokens = tokenize(text)
            lengths[number] = len(tokens)
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, count in counts.items():
                docs, freqs = postings.setdefault(token, ([], []))
                docs.append(number)
                freqs.append(count)

        self.lengths = lengths
        self.average_length = float(lengths.mean()) if self.size else 0.0
        # Store each word's list as small numpy arrays: far less memory than lists.
        self.postings = {
            token: (np.array(docs, dtype=np.int32), np.array(freqs, dtype=np.float32))
            for token, (docs, freqs) in postings.items()
        }

    def idf(self, token: str) -> float:
        """Rare words get a high weight, words in almost every text get almost none."""
        found_in = len(self.postings[token][0])
        return math.log(1 + (self.size - found_in + 0.5) / (found_in + 0.5))

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        """Return up to k (text number, score) pairs, best first. Score 0 is dropped."""
        scores = np.zeros(self.size, dtype=np.float32)
        length_part = self.k1 * (1 - self.b + self.b * self.lengths / max(self.average_length, 1))
        for token in set(tokenize(query)):
            if token not in self.postings:
                continue
            docs, freqs = self.postings[token]
            scores[docs] += self.idf(token) * freqs * (self.k1 + 1) / (freqs + length_part[docs])
        best = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in best if scores[i] > 0]
