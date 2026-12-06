"""Text embeddings: a TF-IDF model built in NumPy from the chunks themselves.

Why TF-IDF: it needs no model download, gives the same vectors on every machine, and matches
words that the guides actually use. Its limit is that it cannot match synonyms that share no
words. A query word that never occurs in the guides has no column, so it contributes nothing.
"""

from __future__ import annotations

import math
import re

import numpy as np

STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i if in
into is it its just me my no not of on or our should so than that the their them then there
these they this to too us was we were what when where which who why will with would you your
about between each over under also only any all more most such some other both same very
explain describe mean means meaning tell say lab labs course guide guides use used using
difference differ work works happen happens
onto before after while once because through during without within upon whose whom whether
each every either neither ever never still yet though although unless until since against among
across toward towards around off out up down again further then here there why need needs must
shall might may have having get gets got make makes made take takes go goes going one two
which whichever either whereas thus hence therefore however
""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    """A deliberately light stemmer: 'pages' -> 'page', 'locks' -> 'lock', 'process' unchanged."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stopwords, lightly stemmed."""
    return [_stem(t) for t in TOKEN_RE.findall(text.lower())
            if len(t) > 1 and t not in STOPWORDS]


def content_terms(text: str) -> set[str]:
    """The distinct key terms of a question (all of them, known or not)."""
    return set(tokenize(text))


class TfidfEmbedder:
    """Sublinear TF times IDF, L2-normalized. Fitted once on the corpus texts."""

    def __init__(self, documents: list[str]) -> None:
        doc_terms = [set(tokenize(d)) for d in documents]
        vocabulary = sorted(set().union(*doc_terms)) if doc_terms else []
        self.vocabulary = {term: i for i, term in enumerate(vocabulary)}
        n = len(documents)
        df = np.zeros(len(vocabulary))
        for terms in doc_terms:
            for term in terms:
                df[self.vocabulary[term]] += 1
        self.idf = np.log((1 + n) / (1 + df)) + 1.0
        self.dim = len(vocabulary)

    def knows(self, term: str) -> bool:
        """True when the (stemmed) term occurs in the guides."""
        return term in self.vocabulary

    def transform(self, text: str) -> np.ndarray:
        """One L2-normalized vector. Words outside the vocabulary are ignored; if none of the
        words are known the zero vector is returned, meaning 'no usable embedding'."""
        vector = np.zeros(self.dim)
        counts: dict[int, int] = {}
        for term in tokenize(text):
            index = self.vocabulary.get(term)
            if index is not None:
                counts[index] = counts.get(index, 0) + 1
        for index, count in counts.items():
            vector[index] = (1.0 + math.log(count)) * self.idf[index]
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector

    def transform_many(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.transform(t) for t in texts]) if texts else np.zeros((0, self.dim))
