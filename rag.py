"""Retrieval-augmented question answering over the course guides (offline, extractive).

Pipeline for one question:
  1. Embed the question with the same TF-IDF model as the chunks.
  2. Retrieve the top k chunks with exact k-NN or HNSW (cosine similarity).
  3. Build the grounded prompt that a language model would receive (shown with --debug).
  4. Generate the answer extractively: the sentences of the retrieved chunks most similar to the
     question, each cited to the passage it came from. Nothing is written that the passages do
     not contain.
  5. Apply the evidence rule. Return an explicit insufficient-evidence answer unless all of the
     following hold:
       a. the question has a usable embedding (at least one word occurs in the guides),
       b. the best passage's similarity is at least `min_score`,
       c. the selected sentences cover at least `min_coverage` of the question's key terms.
     Rule (c) is needed because a similarity threshold alone can pass a question that shares
     many generic words with the guides while asking about something they do not cover.
  6. Premise check (on by default): if any key term of the question never occurs in the guides
     (for example a product or system the guides never mention), the question is refused. An
     unsupported premise often names such a term, and the remaining words can still reach the
     coverage bar without it. Turn this off with require_known_terms=False.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from chunking import Chunk, ChunkConfig, load_corpus, split_sentences
from text_index import TfidfEmbedder, content_terms, tokenize
from vector_index import ExactIndex, HNSWIndex

DEFAULT_GUIDES = Path(__file__).resolve().parent / "data" / "guides"


@dataclass
class Hit:
    rank: int
    chunk_id: str
    source: str
    heading: str
    score: float
    text: str


@dataclass
class Citation:
    number: int
    chunk_id: str
    source: str
    heading: str


@dataclass
class Answer:
    question: str
    status: str                      # "answered" or "insufficient_evidence"
    text: str
    sentences: list[tuple[str, int]] = field(default_factory=list)   # (sentence, citation number)
    citations: list[Citation] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    prompt: str = ""
    method: str = "exact"
    k: int = 4
    top_score: float = 0.0
    coverage: float = 0.0
    missing_terms: list[str] = field(default_factory=list)
    reason: str = ""
    distance_count: int = 0


def build_prompt(question: str, hits: list[Hit]) -> str:
    lines = [
        "You answer questions about the CSAI302 course guides.",
        "Rules:",
        "- Answer only from the numbered passages below.",
        "- Cite the passage number for every factual statement, for example [2].",
        "- If the passages do not answer the question, reply that the course guides do not cover it.",
        "",
        "Passages:",
    ]
    for hit in hits:
        lines.append(f"[{hit.rank}] (source: {hit.source}; section: {hit.heading or 'top of file'})")
        lines.append(hit.text)
        lines.append("")
    lines.append(f"Question: {question}")
    lines.append("Answer:")
    return "\n".join(lines)


class KnowledgeLens:
    def __init__(self, guides_dir: Path = DEFAULT_GUIDES, chunk_config: ChunkConfig | None = None,
                 M: int = 12, seed: int = 0, min_score: float = 0.10, min_coverage: float = 0.5,
                 sentences_per_answer: int = 3, require_known_terms: bool = True) -> None:
        self.chunk_config = chunk_config or ChunkConfig()
        self.chunks: list[Chunk] = load_corpus(Path(guides_dir), self.chunk_config)
        if not self.chunks:
            raise ValueError("the corpus produced no chunks")
        self.embedder = TfidfEmbedder([f"{c.heading} {c.text}" for c in self.chunks])
        self.matrix = self.embedder.transform_many([f"{c.heading} {c.text}" for c in self.chunks])
        self.exact = ExactIndex(self.matrix)
        self.hnsw = HNSWIndex(self.embedder.dim, M=M, seed=seed).build(self.matrix)
        self.min_score = min_score
        self.min_coverage = min_coverage
        self.sentences_per_answer = sentences_per_answer
        self.require_known_terms = require_known_terms

    # ------------------------------------------------------------ retrieval
    def retrieve(self, question: str, k: int = 4, method: str = "exact", ef: int = 50):
        query = self.embedder.transform(question)
        if not np.any(query):
            return query, [], 0
        if method == "exact":
            before = self.exact.distance_count
            ranked = self.exact.search(query, k)
            used = self.exact.distance_count - before
        elif method == "hnsw":
            before = self.hnsw.distance_count
            ranked = self.hnsw.search(query, k, ef=ef)
            used = self.hnsw.distance_count - before
        else:
            raise ValueError("method must be 'exact' or 'hnsw'")
        hits = []
        for rank, (index, score) in enumerate(ranked, start=1):
            chunk = self.chunks[index]
            hits.append(Hit(rank=rank, chunk_id=chunk.chunk_id, source=chunk.source,
                            heading=chunk.heading, score=score, text=chunk.text))
        return query, hits, used

    # ------------------------------------------------------------ answering
    def _extract(self, question: str, hits: list[Hit]):
        """Pick the sentences that best cover the question's key terms, from the retrieved passages.

        A sentence scores by the IDF-weighted share of the question's known terms it contains;
        cosine similarity breaks ties. A sentence that is part of a longer chosen sentence (a
        window boundary cut it in two) is skipped, so no fragment is quoted twice."""
        query_terms = content_terms(question)
        emb = self.embedder
        weight = {t: float(emb.idf[emb.vocabulary[t]]) for t in query_terms if emb.knows(t)}
        total = sum(weight.values())
        qvec = emb.transform(question)
        scored = []
        for hit in hits:
            for sentence in split_sentences(hit.text):
                sentence_terms = set(tokenize(sentence))
                matched = sum(w for t, w in weight.items() if t in sentence_terms)
                if matched <= 0:
                    continue
                cosine = float(emb.transform(sentence) @ qvec)
                scored.append((matched / total, cosine, hit.rank, sentence))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
        chosen: list[tuple[str, int]] = []
        for _, _, rank, sentence in scored:
            if any(sentence in other or other in sentence for other, _ in chosen):
                continue
            chosen.append((sentence, rank))
            if len(chosen) == self.sentences_per_answer:
                break
        return chosen

    def answer(self, question: str, k: int = 4, method: str = "exact", ef: int = 50) -> Answer:
        query, hits, used = self.retrieve(question, k=k, method=method, ef=ef)
        prompt = build_prompt(question, hits) if hits else ""
        result = Answer(question=question, status="insufficient_evidence", text="", hits=hits,
                        prompt=prompt, method=method, k=k, distance_count=used,
                        top_score=hits[0].score if hits else 0.0)
        query_terms = content_terms(question)

        if not np.any(query):
            result.reason = ("the question has no usable embedding: none of its words occur in the "
                             "course guides")
            result.text = "The course guides do not cover this question."
            result.missing_terms = sorted(query_terms)
            return result
        unknown = sorted(t for t in query_terms if not self.embedder.knows(t))
        if self.require_known_terms and unknown:
            result.missing_terms = unknown
            result.reason = (f"key term(s) not in the course guides: {', '.join(unknown)} "
                             "(the question may rest on an unsupported premise)")
            result.text = "The course guides do not cover this question."
            return result
        if result.top_score < self.min_score:
            result.reason = (f"best passage similarity {result.top_score:.3f} is below the minimum "
                             f"{self.min_score:.2f}")
            result.text = "The course guides do not cover this question."
            return result

        sentences = self._extract(question, hits)
        evidence_terms = set()
        for sentence, _ in sentences:
            evidence_terms.update(tokenize(sentence))
        covered = query_terms & evidence_terms
        result.coverage = len(covered) / len(query_terms) if query_terms else 0.0
        result.missing_terms = sorted(query_terms - evidence_terms)
        if not sentences or result.coverage < self.min_coverage:
            result.reason = (f"the evidence covers {result.coverage:.0%} of the question's key terms "
                             f"(minimum {self.min_coverage:.0%}); missing: "
                             f"{', '.join(result.missing_terms) or 'none'}")
            result.text = "The course guides do not cover this question."
            return result

        cited = sorted({rank for _, rank in sentences})
        number_of = {rank: i + 1 for i, rank in enumerate(cited)}
        hit_by_rank = {h.rank: h for h in hits}
        result.citations = [
            Citation(number=number_of[rank], chunk_id=hit_by_rank[rank].chunk_id,
                     source=hit_by_rank[rank].source, heading=hit_by_rank[rank].heading)
            for rank in cited
        ]
        result.sentences = [(s, number_of[rank]) for s, rank in sentences]
        result.text = " ".join(f"{s} [{number_of[rank]}]" for s, rank in sentences)
        result.status = "answered"
        result.reason = "evidence rule satisfied"
        return result


def format_answer(answer: Answer, debug: bool = False) -> str:
    out = []
    if debug:
        out.append(f"== Query inspection ==")
        out.append(f"question : {answer.question}")
        out.append(f"method   : {answer.method}   k = {answer.k}   "
                   f"similarity computations = {answer.distance_count}")
        out.append("retrieved:")
        if not answer.hits:
            out.append("  (none: the query has no usable embedding)")
        for h in answer.hits:
            out.append(f"  {h.rank}. {h.chunk_id}  score {h.score:.3f}  ({h.heading or 'top of file'})")
        out.append(f"evidence : {answer.reason}")
        out.append("== Prompt ==")
        out.append(answer.prompt or "(no prompt: nothing retrieved)")
        out.append("== Answer ==")
    out.append(answer.text)
    if answer.citations:
        out.append("")
        out.append("Sources:")
        for c in answer.citations:
            out.append(f"  [{c.number}] {c.source}  ({c.heading or 'top of file'})  chunk {c.chunk_id}")
    if debug and answer.status == "insufficient_evidence":
        out.append(f"(insufficient evidence: {answer.reason})")
    return "\n".join(out)
