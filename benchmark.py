"""Vector search experiment: exact k-NN versus HNSW at ef = 10 and ef = 50.

Data: 5,000 normalized 64-dimensional vectors drawn from 50 Gaussian clusters (seed 42).
Queries: 10 normalized vectors from the same clusters (seed 7). M = 12 for every HNSW run.
Recall@10 is measured against exact search. Times are means per query; distance counts are
the hardware-independent cost. The script also prints a trace of one HNSW query.

    python benchmark.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vector_index import ExactIndex, HNSWIndex, normalize_rows

N_VECTORS = 5000
DIM = 64
N_QUERIES = 10
K = 10
M = 12
EF_VALUES = (10, 50)
CLUSTERS = 50
SPREAD = 0.35
DATA_SEED = 42
QUERY_SEED = 7
HNSW_SEED = 0
HERE = Path(__file__).resolve().parent


def clustered(count: int, centers: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    labels = rng.integers(0, len(centers), size=count)
    return normalize_rows(centers[labels] + SPREAD * rng.normal(size=(count, centers.shape[1])))


def make_data():
    rng = np.random.default_rng(DATA_SEED)
    centers = rng.normal(size=(CLUSTERS, DIM))
    data = clustered(N_VECTORS, centers, rng)
    queries = clustered(N_QUERIES, centers, np.random.default_rng(QUERY_SEED))
    return data, queries


def recall_at_k(found, truth) -> float:
    return len(set(found) & set(truth)) / len(truth)


def main() -> None:
    data, queries = make_data()
    exact = ExactIndex(data)
    truth = [[i for i, _ in exact.search(q, K)] for q in queries]

    rows = []
    t0 = time.perf_counter()
    times = []
    for q in queries:
        t = time.perf_counter()
        exact.search(q, K)
        times.append(time.perf_counter() - t)
    rows.append({"method": "exact", "ef": None, "recall": 1.0,
                 "distances": float(N_VECTORS), "ms": 1000 * float(np.mean(times))})

    t0 = time.perf_counter()
    hnsw = HNSWIndex(DIM, M=M, seed=HNSW_SEED).build(data)
    build_seconds = time.perf_counter() - t0
    layer_sizes = [len(m) for m in hnsw.members]

    for ef in EF_VALUES:
        recalls, times, distances = [], [], []
        for q, true_ids in zip(queries, truth):
            before = hnsw.distance_count
            t = time.perf_counter()
            found = [i for i, _ in hnsw.search(q, K, ef=ef)]
            times.append(time.perf_counter() - t)
            distances.append(hnsw.distance_count - before)
            recalls.append(recall_at_k(found, true_ids))
        rows.append({"method": "HNSW", "ef": ef, "recall": float(np.mean(recalls)),
                     "distances": float(np.mean(distances)), "ms": 1000 * float(np.mean(times))})

    print(f"Data: {N_VECTORS} x {DIM} normalized vectors, {CLUSTERS} clusters; {N_QUERIES} queries; "
          f"k = {K}; M = {M}")
    print(f"HNSW build: {build_seconds:.1f} s; nodes per layer (layer 0 first): {layer_sizes}\n")
    print("| Method | ef | Recall@10 (mean) | Similarity computations per query | Time per query (ms) |")
    print("|---|---|---|---|---|")
    for r in rows:
        ef = "-" if r["ef"] is None else str(r["ef"])
        print(f"| {r['method']} | {ef} | {r['recall']:.3f} | {r['distances']:,.0f} | {r['ms']:.2f} |")

    # Trace of one HNSW query (query 0, ef = 50).
    trace: dict = {}
    found = hnsw.search(queries[0], K, ef=50, trace=trace)
    print("\nTrace of one HNSW query (query 0, ef = 50):")
    print(f"  entry point: node {trace['entry']} on top layer {trace['entry_level']}")
    print("  greedy descent (layer: node reached, cosine to query):")
    for step in trace["layers"]:
        print(f"    layer {step['layer']}: node {step['node']}  cos {step['similarity']:.4f}")
    print(f"  layer 0 best-first search: {trace['layer0_expanded']} nodes expanded, "
          f"{trace['layer0_visited']} distinct nodes visited, candidate list ef = {trace['ef']}")
    print("  final candidates (node, cosine), best first:")
    for node, score in found:
        marker = "exact" if node in truth[0] else "missed"
        print(f"    {node:>5}  {score:.4f}  ({marker})")
    print(f"  recall@10 for this query: {recall_at_k([n for n, _ in found], truth[0]):.2f}")

    (HERE / "benchmark_results.json").write_text(json.dumps({
        "data": {"vectors": N_VECTORS, "dim": DIM, "clusters": CLUSTERS, "seed": DATA_SEED},
        "queries": {"count": N_QUERIES, "seed": QUERY_SEED}, "k": K, "M": M,
        "build_seconds": build_seconds, "layer_sizes": layer_sizes, "rows": rows,
        "trace": {"entry": trace["entry"], "entry_level": trace["entry_level"],
                  "layers": trace["layers"], "layer0_expanded": trace["layer0_expanded"],
                  "layer0_visited": trace["layer0_visited"], "final": found},
    }, indent=2), encoding="utf-8")
    print("\nWrote benchmark_results.json")


if __name__ == "__main__":
    main()
