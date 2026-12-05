"""Pure-Python/PyMaxflow drop-in for ``pygco.cut_from_graph`` (two-label case).

The original code uses the C++ GCO library through ``pygco``, which needs a C++
compiler to build. For the binary (tumour / background) problem solved here,
alpha-expansion on two labels is a single s-t min-cut, so it can be computed
exactly with PyMaxflow (prebuilt wheels on all platforms).

Energy minimised (same as GCO):
    E(l) = sum_i U[i, l_i] + sum_(i,j,w) w * P[l_i, l_j]

To stay close to GCO, ``w * P`` is computed in int32 arithmetic (GCO's
``EnergyTermType``), including wrap-around. Pairwise terms that end up negative
(non-submodular) cannot be represented in a min-cut graph and are clipped to 0.
"""
import maxflow
import numpy as np


def cut_from_graph(edges, unary_cost, pairwise_cost, n_iter=5, algorithm="expansion"):
    unary = np.asarray(unary_cost)
    if unary.ndim != 2 or unary.shape[1] != 2:
        raise NotImplementedError("pygco_compat only supports two labels")
    pairwise = np.asarray(pairwise_cost, dtype=np.int32)
    edges = np.asarray(edges)
    n = unary.shape[0]

    # Unary terms: shift each row so that min is 0 (does not change the argmin).
    u = unary.astype(np.float64)
    u -= u.min(axis=1, keepdims=True)

    g = maxflow.Graph[float](n, len(edges))
    nodes = g.add_nodes(n)
    # node in sink segment -> label 1 (pays source cap), source segment -> label 0 (pays sink cap)
    g.add_grid_tedges(nodes, u[:, 1], u[:, 0])

    if len(edges):
        i = edges[:, 0].astype(np.int64)
        j = edges[:, 1].astype(np.int64)
        if edges.shape[1] >= 3:
            w = edges[:, 2].astype(np.int32)
        else:
            w = np.ones(len(edges), dtype=np.int32)
        with np.errstate(over="ignore"):
            a, b, c, d = (w * pairwise[x, y] for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)))  # int32 like GCO
        a, b, c, d = (t.astype(np.float64) for t in (a, b, c, d))
        # Reparametrise E(l_i,l_j) = [[A, B], [C, D]] into unary + edge terms (Kolmogorov & Zabih).
        # E = A + (C-A) l_i + (D-C) l_j + (B+C-A-D) (1-l_i) l_j
        unary_i = c - a
        unary_j = d - c
        lam = np.maximum(b + c - a - d, 0.0)  # non-submodular part clipped
        # add linear terms to t-links: positive coefficient -> cost when label 1 (source cap)
        extra = np.zeros((n, 2))
        np.add.at(extra[:, 1], i, np.maximum(unary_i, 0))
        np.add.at(extra[:, 0], i, np.maximum(-unary_i, 0))
        np.add.at(extra[:, 1], j, np.maximum(unary_j, 0))
        np.add.at(extra[:, 0], j, np.maximum(-unary_j, 0))
        mask = (extra[:, 0] > 0) | (extra[:, 1] > 0)
        if mask.any():
            g.add_grid_tedges(nodes[mask], extra[mask, 1], extra[mask, 0])
        # (1 - l_i) * l_j term: cut edge i -> j with capacity lam
        keep = lam > 0
        g.add_edges(i[keep], j[keep], lam[keep], np.zeros(int(keep.sum())))

    g.maxflow()
    return g.get_grid_segments(nodes).astype(np.int32)
