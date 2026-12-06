"""Evaluate KnowledgeLens on the five questions in rag_questions.json.

For every question it records the retrieved sources and scores, the answer and its citations,
and four automatic checks:
  * decision: the system answered when the guides contain the answer, and abstained otherwise;
  * source hit: an expected source appears among the retrieved passages (answerable questions);
  * citation validity: every cited passage was retrieved and every cited sentence appears
    word for word in that passage;
  * key facts: the answer contains each required phrase.
Then it repeats the answerable question with k = 2 and k = 5 and two chunk configurations.

    python evaluate_rag.py                   # exact search, 120-word chunks with 20-word overlap
    python evaluate_rag.py --method hnsw     # the same evaluation with HNSW retrieval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chunking import ChunkConfig
from rag import KnowledgeLens

HERE = Path(__file__).resolve().parent


def check_citations(kl: KnowledgeLens, answer) -> tuple[bool, str]:
    """True when every cited sentence is verbatim in a retrieved passage."""
    if answer.status != "answered":
        return True, "no citations (abstained)"
    retrieved = {h.rank: h for h in answer.hits}
    cited_numbers = {c.number for c in answer.citations}
    for sentence, number in answer.sentences:
        citation = next((c for c in answer.citations if c.number == number), None)
        if citation is None or number not in cited_numbers:
            return False, f"sentence cites unknown passage {number}"
        chunk_ids = {h.chunk_id for h in retrieved.values()}
        if citation.chunk_id not in chunk_ids:
            return False, f"{citation.chunk_id} was not retrieved"
        chunk = next(c for c in kl.chunks if c.chunk_id == citation.chunk_id)
        if sentence not in chunk.text:
            return False, f"sentence not found in {citation.chunk_id}"
    return True, f"{len(answer.sentences)} sentence(s) verified"


def evaluate_question(kl: KnowledgeLens, item: dict, k: int, method: str) -> dict:
    answer = kl.answer(item["question"], k=k, method=method)
    answerable = item["expect"] == "answer"
    retrieved = [{"rank": h.rank, "source": h.source, "chunk_id": h.chunk_id,
                  "score": round(h.score, 4), "heading": h.heading} for h in answer.hits]
    retrieved_sources = {h.source for h in answer.hits}
    expected = set(item["expected_sources"])
    citations_ok, citation_detail = check_citations(kl, answer)
    lower_text = answer.text.lower()
    facts = {phrase: phrase.lower() in lower_text for phrase in item["must_contain"]}
    return {
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "expect": item["expect"],
        "status": answer.status,
        "reason": answer.reason,
        "decision_correct": (answer.status == "answered") == answerable,
        "expected_source_hit": bool(expected & retrieved_sources) if answerable else None,
        "retrieved": retrieved,
        "answer": answer.text,
        "citations": [{"number": c.number, "chunk_id": c.chunk_id, "source": c.source,
                       "heading": c.heading} for c in answer.citations],
        "citation_check": citations_ok,
        "citation_detail": citation_detail,
        "key_facts": facts,
        "key_facts_present": all(facts.values()) if facts else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=0.10)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument("--questions", default=str(HERE / "rag_questions.json"))
    parser.add_argument("--out", default=str(HERE / "evaluation_results.json"))
    args = parser.parse_args()

    config = ChunkConfig(args.chunk_size, args.overlap)
    kl = KnowledgeLens(chunk_config=config, min_score=args.min_score, min_coverage=args.min_coverage)
    spec = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    items = spec["questions"]

    print(f"Corpus: {len(kl.chunks)} chunks, vocabulary {kl.embedder.dim} terms, "
          f"method {args.method}, k {args.k}, chunks {config.size}/{config.overlap} words\n")
    main_results = [evaluate_question(kl, item, args.k, args.method) for item in items]
    for r in main_results:
        print(f"{r['id']} ({r['type']}): status={r['status']}  decision_correct={r['decision_correct']}  "
              f"source_hit={r['expected_source_hit']}  citations_ok={r['citation_check']}  "
              f"key_facts={r['key_facts_present']}")
        print(f"   retrieved: {[x['chunk_id'] + ' ' + str(x['score']) for x in r['retrieved'][:args.k]]}")
        print(f"   answer: {r['answer'][:260]}")
        print(f"   reason: {r['reason']}\n")

    # Comparisons for the answerable question Q1: k = 2 and 5, and two chunk configurations.
    q1 = next(item for item in items if item["expect"] == "answer")
    comparisons = []
    for size, overlap in ((100, 20), (200, 40)):
        kl_cfg = KnowledgeLens(chunk_config=ChunkConfig(size, overlap), min_score=args.min_score,
                               min_coverage=args.min_coverage)
        for k in (2, 5):
            r = evaluate_question(kl_cfg, q1, k, args.method)
            r.update({"chunks": f"{size}/{overlap}", "k": k, "chunk_count": len(kl_cfg.chunks)})
            comparisons.append(r)
    print(f"Comparison for {q1['id']} (same embedding model and search method):")
    for r in comparisons:
        print(f"  chunks {r['chunks']:<7} k={r['k']}  status={r['status']}  "
              f"key_facts={r['key_facts_present']}  sources={sorted({x['source'] for x in r['retrieved']})}")
        print(f"      answer: {r['answer'][:200]}")

    Path(args.out).write_text(json.dumps({
        "method": args.method, "k": args.k, "chunks": f"{config.size}/{config.overlap}",
        "questions": main_results, "comparison": comparisons,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
