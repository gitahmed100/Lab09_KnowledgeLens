"""KnowledgeLens command-line application: ask a question about the course guides.

Examples:
    python main.py "What does the order of a B+ tree mean?"
    python main.py "Why must the log be flushed before a dirty page is written?" --method hnsw --k 3
    python main.py "What is the best recipe for chocolate chip cookies?" --debug
    python main.py            # interactive mode: type questions, empty line to quit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chunking import ChunkConfig
from rag import DEFAULT_GUIDES, KnowledgeLens, format_answer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask questions answered from the CSAI302 guides.")
    parser.add_argument("question", nargs="?", help="the question (omit for interactive mode)")
    parser.add_argument("--method", choices=["exact", "hnsw"], default="exact",
                        help="exact k-NN or the HNSW graph (default: exact)")
    parser.add_argument("--k", type=int, default=4, help="passages to retrieve (default: 4)")
    parser.add_argument("--chunk-size", type=int, default=120, help="words per chunk (default: 120)")
    parser.add_argument("--overlap", type=int, default=20, help="words shared by neighbouring chunks (default: 20)")
    parser.add_argument("--min-score", type=float, default=0.10,
                        help="minimum similarity of the best passage (default: 0.10)")
    parser.add_argument("--min-coverage", type=float, default=0.5,
                        help="minimum share of the question's key terms the evidence must cover (default: 0.5)")
    parser.add_argument("--ef", type=int, default=50, help="HNSW candidate list size at query time (default: 50)")
    parser.add_argument("--M", type=int, default=12, help="HNSW links per node (default: 12)")
    parser.add_argument("--no-premise-check", action="store_true",
                        help="answer even when a key term of the question never occurs in the guides")
    parser.add_argument("--guides", type=Path, default=DEFAULT_GUIDES, help="folder of Markdown guides")
    parser.add_argument("--debug", action="store_true",
                        help="show the search method, ranked passages, the full prompt, and the answer")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.k < 1:
        print("error: --k must be at least 1", file=sys.stderr)
        return 2
    try:
        config = ChunkConfig(args.chunk_size, args.overlap)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        kl = KnowledgeLens(guides_dir=args.guides, chunk_config=config, M=args.M,
                           min_score=args.min_score, min_coverage=args.min_coverage,
                           require_known_terms=not args.no_premise_check)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    def ask(question: str) -> None:
        answer = kl.answer(question, k=args.k, method=args.method, ef=args.ef)
        print(format_answer(answer, debug=args.debug))

    if args.question:
        ask(args.question)
        return 0
    print(f"KnowledgeLens: {len(kl.chunks)} passages indexed. Empty line to quit.")
    while True:
        try:
            question = input("\nquestion> ").strip()
        except EOFError:
            break
        if not question:
            break
        ask(question)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
