"""Vector indexes for KnowledgeLens, written from scratch.

* ExactIndex: compares the query with every stored vector (cosine on normalized vectors).
* HNSWIndex: a simplified Hierarchical Navigable Small World graph.
    - Each vector gets a random top layer from a seeded generator (P(level >= l) decays
      geometrically with l), and every vector is present on layer 0.
    - Each layer keeps a neighbour list per node. A new vector is connected to up to M of the
      most useful existing vectors on each of its layers. "Useful" follows the HNSW diversity
      rule: a candidate is kept only if it is closer to the new vector than to every neighbour
      already kept, so links spread across clusters instead of all pointing into one.
    - Queries descend greedily through the upper layers, then run a best-first search on layer
      0 with a visited set, a candidate min-heap and a bounded result heap of size ef.
  Simplifications: candidate lists come from an exhaustive scan of the layer (allowed by the
  lab brief), links are not pruned by age, and there is no deletion.
"""

from __future__ import annotations

import heapq
import math
import random

import numpy as np


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("cannot normalize a zero vector")
    return matrix / norms


class ExactIndex:
    """Brute-force cosine k-NN. The reference answer for measuring approximate search."""

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = normalize_rows(vectors)
        self.distance_count = 0

    def __len__(self) -> int:
        return len(self.vectors)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        q = normalize_rows(query)
        scores = self.vectors @ q
        self.distance_count += len(self.vectors)
        k = min(k, len(self.vectors))
        top = np.argpartition(-scores, k - 1)[:k]
        order = sorted(top.tolist(), key=lambda i: (-scores[i], i))
        return [(int(i), float(scores[i])) for i in order]


class HNSWIndex:
    def __init__(self, dim: int, M: int = 12, seed: int = 0, candidates: int = 64) -> None:
        if M < 2:
            raise ValueError("M must be at least 2")
        self.dim = dim
        self.M = M
        self.M_max = {0: 2 * M}          # layer 0 may hold twice as many links
        self.level_mult = 1.0 / math.log(M)
        self.seed = seed
        self.candidates = max(candidates, M)
        self.vectors = np.empty((0, dim))
        self.levels: list[int] = []
        self.links: list[dict[int, list[int]]] = []   # links[layer][node] -> neighbours
        self.members: list[list[int]] = []            # nodes present on each layer
        self.entry: int | None = None
        self.max_level = -1
        self.distance_count = 0

    def __len__(self) -> int:
        return len(self.levels)

    # ----------------------------------------------------------- construction
    def _random_level(self, rng: random.Random) -> int:
        return int(-math.log(1.0 - rng.random()) * self.level_mult)

    def _select(self, base_sims: list[tuple[float, int]], m: int) -> list[int]:
        """HNSW neighbour selection: keep candidates that are closer to the base point than to
        any neighbour already kept, then fill the remaining slots with the closest rejects."""
        if len(base_sims) <= m:
            return [node for _, node in base_sims]
        ids = np.array([node for _, node in base_sims])
        pairwise = self.vectors[ids] @ self.vectors[ids].T
        kept: list[int] = []
        rejected: list[int] = []
        for i, (sim_to_base, _) in enumerate(base_sims):
            if len(kept) >= m:
                break
            if all(pairwise[i, j] <= sim_to_base for j in kept):
                kept.append(i)
            else:
                rejected.append(i)
        for i in rejected:
            if len(kept) >= m:
                break
            kept.append(i)
        return [int(ids[i]) for i in kept]

    def build(self, vectors: np.ndarray) -> "HNSWIndex":
        vectors = normalize_rows(vectors)
        if vectors.shape[1] != self.dim:
            raise ValueError("vector dimension does not match the index")
        self.vectors = vectors
        rng = random.Random(self.seed)
        levels = [self._random_level(rng) for _ in range(len(vectors))]
        for node in range(len(vectors)):
            self._insert(node, levels[node])
        return self

    def _insert(self, node: int, level: int) -> None:
        self.levels.append(level)
        while len(self.links) <= level:
            self.links.append({})
            self.members.append([])
        if self.entry is None:
            self.entry = node
            self.max_level = level
            for layer in range(level + 1):
                self.links[layer][node] = []
                self.members[layer].append(node)
            return

        query = self.vectors[node]
        top = self.max_level
        current = self.entry
        for layer in range(top, level, -1):          # greedy descent above the new node's level
            current = self._greedy(query, current, layer)

        for layer in range(min(level, top), -1, -1):
            members = np.array(self.members[layer])
            sims = self.vectors[members] @ query
            self.distance_count += len(members)
            order = np.argsort(-sims, kind="stable")[: self.candidates]
            base_sims = [(float(sims[i]), int(members[i])) for i in order]
            chosen = self._select(base_sims, self.M)
            self.links[layer][node] = list(chosen)
            for other in chosen:
                neighbours = self.links[layer][other]
                neighbours.append(node)
                limit = self.M_max.get(layer, self.M)
                if len(neighbours) > limit:       # shrink an overfull list with the same rule
                    ids = np.array(neighbours)
                    sims_other = self.vectors[ids] @ self.vectors[other]
                    self.distance_count += len(ids)
                    ranked = sorted(((float(s), int(n)) for s, n in zip(sims_other, ids)), reverse=True)
                    self.links[layer][other] = self._select(ranked, limit)
            self.members[layer].append(node)
        for layer in range(min(level, top) + 1, level + 1):   # new top layers: just this node
            self.links[layer][node] = []
            self.members[layer].append(node)
        if level > top:
            self.entry = node
            self.max_level = level

    # --------------------------------------------------------------- queries
    def _sims(self, q: np.ndarray, ids) -> np.ndarray:
        self.distance_count += len(ids)
        return self.vectors[np.asarray(ids)] @ q

    def _greedy(self, q: np.ndarray, start: int, layer: int, trace: list | None = None) -> int:
        current = start
        current_sim = float(self.vectors[current] @ q)
        self.distance_count += 1
        improved = True
        while improved:
            improved = False
            neighbours = self.links[layer].get(current, [])
            if not neighbours:
                break
            sims = self._sims(q, neighbours)
            best = int(np.argmax(sims))
            if sims[best] > current_sim:
                current, current_sim = neighbours[best], float(sims[best])
                improved = True
        if trace is not None:
            trace.append({"layer": layer, "node": current, "similarity": current_sim})
        return current

    def search(self, query: np.ndarray, k: int, ef: int = 50, trace: dict | None = None) -> list[tuple[int, float]]:
        """Return the k best distinct (node, cosine) pairs, best first. ef >= k controls work."""
        if self.entry is None:
            return []
        q = normalize_rows(query)[0] if np.ndim(query) == 2 else normalize_rows(query)
        ef = max(ef, k)
        layer_steps: list[dict] = [] if trace is not None else None
        current = self.entry
        for layer in range(self.max_level, 0, -1):
            current = self._greedy(q, current, layer, layer_steps)
        visited = {current}
        start_sim = float(self.vectors[current] @ q)
        candidates = [(-start_sim, current)]      # max-heap on similarity
        results = [(start_sim, current)]          # min-heap on similarity, at most ef items
        expanded = 0
        while candidates:
            neg_sim, node = heapq.heappop(candidates)
            if len(results) >= ef and -neg_sim < results[0][0]:
                break                             # best unexplored candidate is worse than the worst kept
            expanded += 1
            fresh = [n for n in self.links[0].get(node, []) if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for sim, n in zip(self._sims(q, fresh), fresh):
                sim = float(sim)
                if len(results) < ef or sim > results[0][0]:
                    heapq.heappush(candidates, (-sim, n))
                    heapq.heappush(results, (sim, n))
                    if len(results) > ef:
                        heapq.heappop(results)
        if trace is not None:
            trace.update({
                "entry": self.entry,
                "entry_level": self.levels[self.entry],
                "layers": layer_steps,
                "layer0_expanded": expanded,
                "layer0_visited": len(visited),
                "ef": ef,
            })
        ranked = sorted(results, key=lambda item: (-item[0], item[1]))[:k]
        return [(int(n), float(s)) for s, n in ranked]
