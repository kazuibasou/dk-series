"""
Tests of the importance weights of the exact samplers.

The exact samplers randomize_d1_exact (Del Genio et al. 2010), the bipartite
sampler _randomize_bipartite_exact (Kim et al. 2012) and randomize_d2_exact
(Bassler et al. 2015) draw a realization G and return log w, the logarithm
of its importance weight. The weights are unbiased if E[w 1{G}] = 1 for every
realization G, where the expectation is over the random choices of the
sampler.

A scripted random number generator enumerates every branch of rng.integers,
the only random function that the samplers use, so the decision tree of a
sampler is evaluated exactly, without sampling error. For every graph G in
the set Omega of all realizations, listed by brute force, the tests check
that the sum of (probability of the leaf) x w over the leaves that output G
equals 1. This checks at once that every realization can be drawn, that no
other graph is drawn, that E[w] = |Omega|, and that the weighted output is
uniform on Omega.
"""
import itertools
import math
from collections import defaultdict

import numpy as np
import pytest

from dk_series._core import (
    _randomize_bipartite_exact, randomize_d1_exact, randomize_d2_exact,
    _compute_degrees, _compute_jdm,
)


class _ScriptedRNG:
    """Stand-in for numpy.random.Generator whose integers() follows a script.

    The i-th call returns low + prefix[i] (low + 0 after the end of the
    prefix) and records the number of possible values in branching.
    """

    def __init__(self, prefix):
        self.prefix, self.pos, self.branching = prefix, 0, []

    def integers(self, low, high=None):
        if high is None:
            low, high = 0, low
        n = int(high) - int(low)
        if n < 1:
            raise ValueError("high <= low")
        c = self.prefix[self.pos] if self.pos < len(self.prefix) else 0
        self.branching.append(n)
        self.pos += 1
        return int(low) + c


def _enumerate_tree(fn):
    """Run fn(rng) along every branch of its decision tree.

    Returns a list of (probability of the leaf, result of fn) pairs, one per
    leaf. The branches are visited in depth-first order, with the last
    choice that still has an untried value advanced at each step.
    """
    out, prefix = [], []
    while True:
        rng = _ScriptedRNG(prefix)
        res = fn(rng)
        b = rng.branching
        ch = list(prefix) + [0] * (len(b) - len(prefix))
        out.append((float(np.prod([1.0 / x for x in b])), res))
        k = len(b) - 1
        while k >= 0 and ch[k] >= b[k] - 1:
            k -= 1
        if k < 0:
            return out
        prefix = ch[:k] + [ch[k] + 1]


def _all_bipartite(du, dv):
    """All simple bipartite graphs with degrees du and dv, as sets of (i, j)."""
    out = []
    for bits in itertools.product((0, 1), repeat=len(du) * len(dv)):
        m = np.array(bits).reshape(len(du), len(dv))
        if list(m.sum(1)) == list(du) and list(m.sum(0)) == list(dv):
            out.append(frozenset((i, j) for i in range(len(du)) for j in range(len(dv)) if m[i, j]))
    return out


def _all_graphs(N, keep):
    """All simple graphs on the nodes 0..N-1 whose edge list E satisfies keep(E)."""
    pairs = list(itertools.combinations(range(N), 2))
    out = []
    for bits in itertools.product((0, 1), repeat=len(pairs)):
        E = [p for p, b in zip(pairs, bits) if b]
        if keep(E):
            out.append(frozenset(E))
    return out


def _check_exact(leaves, omega):
    """Check that every leaf outputs a graph of omega and that E[w 1{G}] = 1 for every G in omega."""
    wp = defaultdict(float)
    for p, (g, lw) in leaves:
        assert g in omega, "sampler produced a graph outside the target set"
        wp[g] += p * math.exp(lw)
    for g in omega:
        assert wp[g] == pytest.approx(1.0, abs=1e-9), "E[w 1{G}] != 1"


@pytest.mark.parametrize("du,dv", [((2, 2, 2), (2, 2, 2)), ((3, 2, 2, 1), (3, 2, 2, 1)),
                                   ((2, 2, 2, 1, 1), (3, 3, 2)), ((2, 2, 2, 2), (4, 2, 2))])
def test_bipartite_exact_unbiased(du, dv):
    """Check E[w 1{G}] = 1 for every simple bipartite graph with degrees du and dv."""
    omega = set(_all_bipartite(du, dv))

    def run(rng):
        e, lw = _randomize_bipartite_exact(np.arange(len(du)), np.arange(len(dv)),
                                           np.array(du), np.array(dv), rng)
        return frozenset((int(a), int(b)) for a, b in e), lw
    _check_exact(_enumerate_tree(run), omega)


@pytest.mark.parametrize("deg", [(3, 3, 2, 2, 2, 2), (4, 3, 3, 2, 2, 2), (3, 3, 3, 3, 2, 2),
                                 (4, 4, 2, 2, 1, 1)])  # the last one exercises the star-constrained test (Theorem 2)
def test_d1_exact_unbiased(deg):
    """Check E[w 1{G}] = 1 for every simple graph with the degree sequence deg."""
    N = len(deg)
    omega = set(_all_graphs(N, lambda E: list(_compute_degrees(N, np.array(E, dtype=np.int64).reshape(-1, 2))) == list(deg)))

    def run(rng):
        e, lw = randomize_d1_exact(N, np.empty((0, 2), dtype=np.int64), np.array(deg), rng)
        return frozenset(map(tuple, e.tolist())), lw
    _check_exact(_enumerate_tree(run), omega)


@pytest.mark.parametrize("edges", [
    [(0, 2), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (3, 5), (4, 5)],            # 6 nodes, |Omega| = 42
    [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (1, 4), (1, 5), (2, 5), (2, 3)],    # 6 nodes, |Omega| = 6
])
def test_d2_exact_unbiased(edges):
    """Check E[w 1{G}] = 1 for every simple graph with the degrees and the joint degree matrix of edges."""
    e = np.array(edges, dtype=np.int64)
    N = int(e.max()) + 1
    deg = _compute_degrees(N, e)
    jdm = _compute_jdm(N, e, deg)
    omega = set(_all_graphs(N, lambda E: len(E) == len(edges) and
                            list(_compute_degrees(N, np.array(E, dtype=np.int64))) == list(deg) and
                            _compute_jdm(N, np.array(E, dtype=np.int64), deg) == jdm))

    def run(rng):
        out, lw = randomize_d2_exact(N, e, deg, rng)
        return frozenset((min(a, b), max(a, b)) for a, b in out.tolist()), lw
    _check_exact(_enumerate_tree(run), omega)
