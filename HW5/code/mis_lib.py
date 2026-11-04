"""Graph utilities for the SI252 HW5 conflict graph.

Structure (re-extracted programmatically from hw5.pdf p.11 at 300 dpi,
node positions via HoughCircles, edges via straight-segment ink coverage;
all 36 edges verified against the rendered figure):

  * Inner ring, nodes 1..12: four triangles
        {1,5,9}, {2,6,10}, {3,7,11}, {4,8,12}
    (each inner node has its two triangle partners).
  * Outer ring, nodes 13..24: the 12-cycle 13-14-...-24-13.
  * Spokes i <-> i+12 for i = 1..12.

24 vertices, 36 edges, every vertex has degree 3. The graph is NOT bipartite
(it contains triangles).

Exact independent-set statistics (exhaustive enumeration, see exact.py):
  total IS = 30,247; alpha = 9; number of MIS = 168.
"""

N = 24
TRIS = ((1, 5, 9), (2, 6, 10), (3, 7, 11), (4, 8, 12))


def _build_edges():
    e = set()
    for a, b, c in TRIS:
        e |= {frozenset((a, b)), frozenset((a, c)), frozenset((b, c))}
    for i in range(12):
        e.add(frozenset((13 + i, 13 + (i + 1) % 12)))  # outer ring
        e.add(frozenset((1 + i, 13 + i)))              # spokes
    return sorted(tuple(sorted(t)) for t in e)


EDGES = _build_edges()

# 1-indexed adjacency; index 0 unused.
NEIGHB = [set() for _ in range(N + 1)]
for _a, _b in EDGES:
    NEIGHB[_a].add(_b)
    NEIGHB[_b].add(_a)
NEIGHB = [frozenset(s) for s in NEIGHB]


def is_feasible(S):
    """True iff S (an iterable of 1..24) is an independent set."""
    S = set(S)
    return all(not (NEIGHB[v] & S - {v}) for v in S) and all(1 <= v <= N for v in S)


def obj(S):
    """Objective |S|."""
    return len(S)
