"""Executable tests for KnowledgeLens: exact ranking, HNSW, chunking, citations, abstention.

    python test_search.py
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from chunking import ChunkConfig, chunk_markdown, window_words
from rag import KnowledgeLens
from vector_index import ExactIndex, HNSWIndex, normalize_rows


def brute_force_top_k(vectors: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    q = query / np.linalg.norm(query)
    scores = [(-(float(v @ q) / np.linalg.norm(v)), i) for i, v in enumerate(vectors)]
    return [i for _, i in sorted(scores)[:k]]


class ExactRankingTests(unittest.TestCase):
    def test_exact_search_matches_brute_force_order_and_scores(self):
        rng = np.random.default_rng(1)
        vectors = rng.normal(size=(200, 16))
        query = rng.normal(size=16)
        results = ExactIndex(vectors).search(query, 7)
        self.assertEqual([i for i, _ in results], brute_force_top_k(vectors, query, 7))
        scores = [s for _, s in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len({i for i, _ in results}), 7)           # distinct results
        self.assertAlmostEqual(results[0][1], float(normalize_rows(vectors)[results[0][0]] @ normalize_rows(query)), places=9)

    def test_k_larger_than_corpus_returns_everything(self):
        vectors = np.eye(4)
        results = ExactIndex(vectors).search(np.array([1.0, 0.2, 0.0, 0.0]), 10)
        self.assertEqual(len(results), 4)
        self.assertEqual(results[0][0], 0)


class HNSWTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        centers = rng.normal(size=(20, 32))
        labels = rng.integers(0, 20, size=800)
        cls.vectors = normalize_rows(centers[labels] + 0.35 * rng.normal(size=(800, 32)))
        cls.queries = normalize_rows(centers[rng.integers(0, 20, size=30)] + 0.35 * rng.normal(size=(30, 32)))
        cls.index = HNSWIndex(32, M=12, seed=0).build(cls.vectors)
        cls.exact = ExactIndex(cls.vectors)

    def test_every_vector_is_on_layer_zero_and_entry_is_on_top(self):
        self.assertEqual(len(self.index.members[0]), len(self.vectors))
        self.assertEqual(sorted(self.index.members[0]), list(range(len(self.vectors))))
        top = self.index.max_level
        self.assertEqual(self.index.levels[self.index.entry], top)
        self.assertTrue(all(len(self.index.members[l]) <= len(self.index.members[l - 1])
                            for l in range(1, len(self.index.members))))

    def test_results_are_distinct_best_first_and_recall_is_high(self):
        recalls = []
        for q in self.queries:
            found = self.index.search(q, 10, ef=50)
            ids = [i for i, _ in found]
            self.assertEqual(len(ids), len(set(ids)))              # distinct
            self.assertEqual(len(ids), 10)
            scores = [s for _, s in found]
            self.assertEqual(scores, sorted(scores, reverse=True))  # best first
            truth = {i for i, _ in self.exact.search(q, 10)}
            recalls.append(len(truth & set(ids)) / 10)
        self.assertGreaterEqual(np.mean(recalls), 0.95)

    def test_larger_ef_never_lowers_recall_on_average(self):
        def mean_recall(ef):
            vals = []
            for q in self.queries:
                truth = {i for i, _ in self.exact.search(q, 10)}
                vals.append(len({i for i, _ in self.index.search(q, 10, ef=ef)} & truth) / 10)
            return float(np.mean(vals))
        self.assertGreaterEqual(mean_recall(50), mean_recall(10))


class ChunkingTests(unittest.TestCase):
    MARKDOWN = """# Lab 9 Guide

## Locks

Locks protect rows. Readers wait for writers under strict locking.

```python
def not_prose():
    return "this code must not be indexed"
```

| Term | Meaning |
|---|---|
| lsn | log sequence number |

## Empty section

"""

    def test_headings_code_and_tables(self):
        chunks = chunk_markdown(self.MARKDOWN, "lab09/x.md", ChunkConfig(size=50, overlap=5))
        self.assertTrue(chunks)
        self.assertTrue(all("not_prose" not in c.text for c in chunks))
        locks = [c for c in chunks if "Locks protect rows" in c.text]
        self.assertEqual(len(locks), 1)
        self.assertEqual(locks[0].heading, "Lab 9 Guide > Locks")
        self.assertIn("lsn; log sequence number.", " ".join(c.text for c in chunks))

    def test_no_empty_chunks_and_unique_ids(self):
        chunks = chunk_markdown(self.MARKDOWN * 3, "lab09/x.md", ChunkConfig(size=7, overlap=2))
        self.assertTrue(all(c.text.strip() for c in chunks))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))

    def test_windows_overlap_by_exactly_the_configured_words(self):
        words = [f"w{i}" for i in range(30)]
        windows = [w.split() for w in window_words(words, size=10, overlap=3)]
        self.assertEqual(windows[0], words[0:10])
        self.assertEqual(windows[1][:3], words[7:10])          # 3 words shared with the previous window
        self.assertEqual(windows[-1][-1], "w29")               # the end of the text is always covered

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            ChunkConfig(size=10, overlap=10)
        with self.assertRaises(ValueError):
            ChunkConfig(size=0, overlap=0)


class RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kl = KnowledgeLens()

    def test_citations_resolve_to_retrieved_passages_and_quote_them_exactly(self):
        answer = self.kl.answer("Why must the log be flushed before a dirty page is written?", k=4)
        self.assertEqual(answer.status, "answered")
        retrieved = {h.chunk_id: h for h in answer.hits}
        self.assertTrue(answer.citations)
        for citation in answer.citations:
            self.assertIn(citation.chunk_id, retrieved)           # the source was actually retrieved
            self.assertEqual(citation.source, retrieved[citation.chunk_id].source)
        numbers = {c.number for c in answer.citations}
        for sentence, number in answer.sentences:
            self.assertIn(number, numbers)
            cited = next(c for c in answer.citations if c.number == number)
            self.assertIn(sentence, retrieved[cited.chunk_id].text)   # verbatim support
        self.assertTrue(all(f"[{c.number}]" in answer.text for c in answer.citations))

    def test_unrelated_question_is_refused_without_citations(self):
        answer = self.kl.answer("What is the best recipe for chocolate chip cookies?")
        self.assertEqual(answer.status, "insufficient_evidence")
        self.assertEqual(answer.citations, [])
        self.assertIn("not in the course guides", answer.reason)
        self.assertEqual(answer.text, "The course guides do not cover this question.")

    def test_query_without_usable_words_has_no_embedding(self):
        answer = self.kl.answer("What is it?")
        self.assertEqual(answer.status, "insufficient_evidence")
        self.assertEqual(answer.hits, [])
        self.assertIn("no usable embedding", answer.reason)

    def test_unsupported_premise_is_refused(self):
        answer = self.kl.answer("Since Raft elects a leader after a timeout, how many votes does Raft need?")
        self.assertEqual(answer.status, "insufficient_evidence")
        self.assertIn("raft", answer.missing_terms)
        self.assertEqual(answer.citations, [])

    def test_hnsw_method_gives_the_same_refusal_and_valid_citations(self):
        refused = self.kl.answer("Describe the taste of a cookie.", method="hnsw")
        self.assertEqual(refused.status, "insufficient_evidence")
        answered = self.kl.answer("What does MVCC snapshot isolation guarantee for readers?", method="hnsw")
        ids = {h.chunk_id for h in answered.hits}
        self.assertTrue(all(c.chunk_id in ids for c in answered.citations))


if __name__ == "__main__":
    unittest.main(verbosity=2)
