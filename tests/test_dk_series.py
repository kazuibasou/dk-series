"""
Tests for the dk_series package.

randomize() on the bundled networks:
  - d = 0, 1, 1.5, 2, 2.1, 2.5 with simple=True (the default), and
    d = 0, 1, 2 with simple=False (d = 1.5, 2.1 and 2.5 accept only
    simple=True)
  - Networks: soc-karate and soc-dolphins (small), ca-netscience, ca-csphd
    and example-network (larger)
  - Each combination runs once with seed=0 and the default arguments
    (rand_cached), and the tests that check it share the result.
  - Checks: edge count, simple output (simple=True), degree of every node
    (d >= 1), joint degree matrix (d = 2, 2.1, 2.5), reproducibility, and
    the info dict returned with return_info=True.

Other tests:
  - read_network() and write_network(): self-loops and repeated edges are
    kept, errors give the line number, files without edges are rejected
  - num, return_info, input validation, the check that the input is a
    simple graph (simple=True), multigraph input (simple=False)
  - Exact samplers and internal functions: graphical inputs, rejected
    inputs and error paths
  - Swaps and rewiring: graphs without swappable pairs, the cap on pair
    draws, method, tol, mixing_coeff, the order of the random numbers, and
    the distance D in info
  - d = 2.1: D is the relative difference of the average clustering
    coefficient, the starting graph is that of d = 2.5, 'strict' stops
    when D evaluates to 0.0, and 'annealing' (its initial temperature
    included) depends on the target only through the average clustering
    coefficient
  - The Numba kernels called directly: which attempts count, the acceptance
    rules of 'greedy', 'strict' and 'annealing', and the tolerance band
  - Output frequencies on small graphs whose realizations can be listed
  - Printing (verbose), compare() and compare_multiple(), to_networkx()
    and to_igraph()

tests/test_exact_unbiased.py checks the importance weights of the exact
samplers by enumerating their decision trees.
"""

import contextlib
import faulthandler
import functools
import inspect
import itertools
import math
import os
import re
import sys
import warnings
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

import dk_series
from dk_series import _core, _numba_core
from dk_series._core import (
    _check_jdm_graphical,
    _compute_jdm,
    _randomize_bipartite_exact,
    _sample_degree_spectra,
    randomize_d0,
    randomize_d1_exact,
    randomize_d1_mixed,
    randomize_d2_exact,
    randomize_d2_mixed,
)


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def is_simple(edges):
    """Return (n_self_loops, n_multi_edges)."""
    self_loops = sum(1 for u, v in edges if u == v)
    seen = set()
    multi = 0
    for u, v in edges:
        key = (min(u, v), max(u, v))
        if key in seen:
            multi += 1
        seen.add(key)
    return self_loops, multi


def edge_set(edges):
    """Return the edges as a frozenset of (smaller, larger) node pairs."""
    return frozenset((min(int(u), int(v)), max(int(u), int(v))) for u, v in edges)


def node_degrees(edges, N):
    """Return the degree of each node 0..N-1; a self-loop adds 2."""
    return np.bincount(np.asarray(edges, dtype=np.int64).ravel(), minlength=N)


def jdm_counts(edges, N):
    """Return the number of edges for each pair (smaller, larger) of end-node
    degrees, counting multi-edges with their multiplicity."""
    deg = node_degrees(edges, N)
    return Counter((int(min(deg[u], deg[v])), int(max(deg[u], deg[v])))
                   for u, v in np.asarray(edges).tolist())


def is_graphical(seq):
    """Erdős–Gallai test: True if some simple graph has the degree sequence seq."""
    d = sorted((int(x) for x in seq), reverse=True)
    if any(x < 0 for x in d) or sum(d) % 2:
        return False
    for k in range(1, len(d) + 1):
        if sum(d[:k]) > k * (k - 1) + sum(min(x, k) for x in d[k:]):
            return False
    return True


def all_realizations(N, edges, same_jdm):
    """Return all simple graphs on the nodes 0..N-1 in which every node has its
    degree in edges (and, if same_jdm, the joint degree matrix of edges is
    kept), as frozensets of (smaller, larger) node pairs."""
    deg = node_degrees(edges, N)
    jdm = jdm_counts(edges, N)
    out = set()
    for cand in itertools.combinations(itertools.combinations(range(N), 2), len(edges)):
        if not np.array_equal(node_degrees(cand, N), deg):
            continue
        if same_jdm and jdm_counts(cand, N) != jdm:
            continue
        out.add(frozenset(cand))
    return out


def tv_to_uniform(samples, omega):
    """Total variation distance between the empirical distribution of samples
    and the uniform distribution on omega."""
    counts = Counter(edge_set(s) for s in samples)
    assert set(counts) <= omega, "an output is not one of the listed realizations"
    n = len(samples)
    return 0.5 * sum(abs(counts.get(g, 0) / n - 1.0 / len(omega)) for g in omega)


@contextlib.contextmanager
def abort_after(seconds, capsys):
    """Stop the test run with a traceback of all threads if the block runs
    longer than seconds.

    A Numba loop that does not return cannot be interrupted from Python, so
    the watchdog thread of faulthandler ends the process instead. Output
    capture is turned off inside the block so that the traceback reaches
    the terminal.
    """
    stream = sys.__stderr__
    try:
        stream.fileno()
    except (AttributeError, OSError, ValueError):
        yield
        return
    with capsys.disabled():
        faulthandler.dump_traceback_later(seconds, exit=True, file=stream)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()


def kernel_inputs(edges, avg_cc=False):
    """Return (N, degrees, k_size, coeff, tri) for calling the Numba kernels on edges.

    coeff[k] is 2 / (k (k - 1)) / N_k (target c(k): rewiring_loop_d15 and rewiring_loop_d25), or
    2 / (k (k - 1)) if avg_cc (target the average clustering coefficient: rewiring_loop_d21), for
    k >= 2 with N_k > 0.
    """
    N = int(edges.max()) + 1
    deg = node_degrees(edges, N).astype(np.int64)
    k_size = int(deg.max()) + 1
    N_k = np.bincount(deg, minlength=k_size)
    coeff = np.zeros(k_size, dtype=np.float64)
    for k in range(2, k_size):
        if N_k[k] > 0:
            coeff[k] = 2.0 / (k * (k - 1)) if avg_cc else 2.0 / (k * (k - 1)) / N_k[k]
    tri = _numba_core.triangles_per_class(N, edges, deg, k_size)
    return N, deg, k_size, coeff, tri


def kernel_inputs_for(kernel, edges):
    """kernel_inputs with the coefficients of the given rewiring kernel."""
    return kernel_inputs(edges, avg_cc=(kernel == "rewiring_loop_d21"))


def avg_cc_dist(tri_target, tri, coeff):
    """dist of the average-clustering mode computed in Python: |sum over k >= 2, in increasing k,
    of coeff[k] * (tri_target[k] - tri[k])|."""
    s = 0.0
    for k in range(2, len(coeff)):
        s += coeff[k] * (int(tri_target[k]) - int(tri[k]))
    return abs(s)


def no_pair_message(d):
    """The warning of randomize() when no pair of edges can be swapped."""
    constraint = "degree sequence" if d in (1, 1.5) else "joint degree matrix"
    return (f"No pair of edges can be swapped while preserving the {constraint}; "
            "no swaps were performed.")


CAP_MESSAGE = ("Swappable pairs of edges are very rare in this graph, so the swaps stopped before "
               "the planned number of attempts.")


# -----------------------------------------------------------------------
# Data and fixtures
# -----------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

NETWORK_FILES = {
    "karate": "soc-karate.txt",
    "dolphins": "soc-dolphins.txt",
    "example_net": "example-network.txt",
    "netscience": "ca-netscience.txt",
    "csphd": "ca-csphd.txt",
}
NETWORKS = list(NETWORK_FILES)

ALL_D = [0, 1, 1.5, 2, 2.1, 2.5]
# (d, simple) combinations accepted by randomize()
D_SIMPLE = [(d, True) for d in ALL_D] + [(d, False) for d in (0, 1, 2)]
# d of the models that rewire toward a clustering target, the d of their starting graph, and the
# key of compare() that equals their distance D
REWIRING_D = [1.5, 2.1, 2.5]
START_D = {1.5: 1, 2.1: 2, 2.5: 2}
DIST_KEY = {1.5: "ddcc_l1", 2.1: "avg_cc_l1", 2.5: "ddcc_l1"}
# Rewiring kernels and the d of their starting graph
KERNEL_START = [("rewiring_loop_d15", 1), ("rewiring_loop_d21", 2), ("rewiring_loop_d25", 2)]
REWIRING_KERNELS = [kernel for kernel, _ in KERNEL_START]
COMPARE_KEYS = ["degree_dist_l1", "jdm_l1", "ddcc_l1", "avg_cc_l1"]

INFO_KEYS = {"initial_distance", "final_distance", "stop_reason",
             "n_attempts", "n_accepted", "log_weight"}
STOP_REASONS = {"max_attempts", "tolerance", "no_rewirable_pair"}

# Simple graph with swappable pairs for d = 1 and d = 2 and no triangles
HEXAGON_CHORD = np.array([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)], dtype=np.int64)
# Two disjoint copies of K4 (3-regular, 8 nodes)
TWO_K4 = np.array([(a, b) for base in (0, 4) for a in range(base, base + 4)
                   for b in range(a + 1, base + 4)], dtype=np.int64)
# K_{3,3}: 3-regular, 6 nodes, no triangles
K33 = np.array([(a, b) for a in range(3) for b in range(3, 6)], dtype=np.int64)
# Circulant graph C_50(1, 2): 4-regular, 50 nodes, 100 edges, 3 triangles at every node
C50 = np.array(sorted({tuple(sorted((i, (i + s) % 50))) for i in range(50) for s in (1, 2)}),
               dtype=np.int64)

# Cap on pair draws for the kernels called directly in the tests (never reached there)
BIG = 10**9


@functools.lru_cache(maxsize=None)
def load_network(name):
    """Read a bundled network once per session; the arrays are read-only."""
    edges, node_map = dk_series.read_network(os.path.join(DATA_DIR, NETWORK_FILES[name]))
    edges.flags.writeable = False
    node_map.flags.writeable = False
    return edges, node_map


@pytest.fixture(scope="module")
def karate():
    return load_network("karate")


@pytest.fixture(scope="module")
def dolphins():
    return load_network("dolphins")


@pytest.fixture(scope="module")
def example_net():
    return load_network("example_net")


@pytest.fixture(scope="module")
def netscience():
    return load_network("netscience")


@pytest.fixture(scope="module")
def csphd():
    return load_network("csphd")


_RAND_CACHE = {}


def rand_cached(network_name, d, simple=True, seed=0, method="annealing", tol=None,
                mixing_coeff=100, rewiring_coeff=500):
    """Return (rand_edges, info) of randomize() on a bundled network.

    Each combination of the arguments runs only once per session; the
    returned array is read-only.
    """
    key = (network_name, d, simple, seed, method, tol, mixing_coeff, rewiring_coeff)
    if key not in _RAND_CACHE:
        edges, _ = load_network(network_name)
        rand, info = dk_series.randomize(
            edges, d=d, seed=seed, simple=simple, method=method, tol=tol,
            mixing_coeff=mixing_coeff, rewiring_coeff=rewiring_coeff, return_info=True)
        rand.flags.writeable = False
        _RAND_CACHE[key] = (rand, info)
    return _RAND_CACHE[key]


def kernel_karate():
    """karate as a writable int64 edge array, the target of the kernels called directly."""
    return np.array(load_network("karate")[0], dtype=np.int64)


def kernel_start(d):
    """A starting graph for the rewiring kernels: the output of randomize() on karate for
    d=1 (degree-preserving kernels) or d=2 (JDM-preserving kernels), seed 0."""
    return np.array(rand_cached("karate", d)[0], dtype=np.int64)


# -----------------------------------------------------------------------
# Reading and writing networks
# -----------------------------------------------------------------------

class TestIO:
    def test_read_returns_correct_types(self, karate):
        """Check the types, shapes and dtypes returned by read_network()."""
        edges, node_map = karate
        assert isinstance(edges, np.ndarray)
        assert isinstance(node_map, np.ndarray)
        assert edges.ndim == 2 and edges.shape[1] == 2
        assert edges.dtype == np.int64
        assert node_map.dtype == np.int64

    @pytest.mark.parametrize("network_name,expected_nodes,expected_edges", [
        ("karate",      34,   78),
        ("dolphins",    62,  159),
        ("example_net", None, 1996),
        ("netscience",  None,  914),
        ("csphd",       None, 1740),
    ])
    def test_read_edge_count(self, request, network_name, expected_nodes, expected_edges):
        """Check the numbers of edges (and nodes) of the bundled networks."""
        edges, node_map = request.getfixturevalue(network_name)
        assert len(edges) == expected_edges
        if expected_nodes is not None:
            assert len(node_map) == expected_nodes

    @pytest.mark.parametrize("network_name", NETWORKS)
    def test_original_is_simple(self, request, network_name):
        """Check that the bundled networks are simple graphs."""
        edges, _ = request.getfixturevalue(network_name)
        sl, me = is_simple(edges)
        assert sl == 0 and me == 0, \
            f"{network_name}: {sl} self-loops, {me} multi-edges in original"

    def test_write_read_roundtrip(self, karate, tmp_path):
        """Check that write_network() and read_network() round-trip a network."""
        edges, node_map = karate
        path = tmp_path / "karate.txt"
        dk_series.write_network(path, edges, node_map)
        edges2, node_map2 = dk_series.read_network(path)
        assert np.array_equal(edges2, edges)
        assert np.array_equal(node_map2, node_map)

    def test_write_read_roundtrip_keeps_multi_edges(self, tmp_path):
        """Check that self-loops and repeated edges are written and read back as they are."""
        edges = np.array([(0, 1), (1, 0), (0, 1), (2, 2), (1, 2)], dtype=np.int64)
        node_map = np.array([10, 20, 30], dtype=np.int64)
        path = tmp_path / "multi.txt"
        dk_series.write_network(path, edges, node_map)
        assert path.read_text().splitlines() == ["10 20", "20 10", "10 20", "30 30", "20 30"]
        edges2, node_map2 = dk_series.read_network(path)
        assert np.array_equal(edges2, edges)
        assert np.array_equal(node_map2, node_map)

    def test_read_keeps_self_loops_and_duplicates(self, tmp_path):
        """Check that every data line becomes one edge and that comments, blank lines and extra columns are skipped."""
        path = tmp_path / "net.txt"
        path.write_text("# comment\n\n5 7\n7 5\n5 7 0.5\n  9 9  \n7 9\n")
        edges, node_map = dk_series.read_network(path)
        assert edges.tolist() == [[0, 1], [1, 0], [0, 1], [2, 2], [1, 2]]
        assert node_map.tolist() == [5, 7, 9]

    @pytest.mark.parametrize("bad_line", ["1", "a b", "1.0 2.0", "1,2", "% comment"])
    def test_read_error_gives_line_number(self, tmp_path, bad_line):
        """Check that a line without two integer node IDs raises ValueError with the file name and line number
        (raised from None)."""
        path = tmp_path / "bad.txt"
        path.write_text(f"1 2\n# comment\n{bad_line}\n2 3\n")
        expected = f"{path}:3: expected two integer node IDs, got {bad_line!r}"
        with pytest.raises(ValueError, match=re.escape(expected)) as excinfo:
            dk_series.read_network(path)
        assert excinfo.value.__cause__ is None and excinfo.value.__suppress_context__

    @pytest.mark.parametrize("content", ["", "# only a comment\n\n"])
    def test_read_file_without_edges(self, tmp_path, content):
        """Check that a file without edges raises ValueError."""
        path = tmp_path / "empty.txt"
        path.write_text(content)
        with pytest.raises(ValueError, match=re.escape(f"No edges found in {path}")):
            dk_series.read_network(path)


# -----------------------------------------------------------------------
# Randomization: edge count (all networks x all accepted (d, simple))
# -----------------------------------------------------------------------

@pytest.mark.parametrize("network_name", NETWORKS)
@pytest.mark.parametrize("d,simple", D_SIMPLE)
class TestEdgeCount:
    def test_edge_count_preserved(self, network_name, d, simple):
        """Check that the output is an int64 array with the shape of the input and node indices 0..N-1."""
        edges, _ = load_network(network_name)
        rand, _ = rand_cached(network_name, d, simple)
        assert isinstance(rand, np.ndarray)
        assert rand.shape == edges.shape
        assert rand.dtype == np.int64
        assert rand.min() >= 0 and rand.max() <= edges.max()


# -----------------------------------------------------------------------
# Randomization: simple output (simple=True, all networks)
# -----------------------------------------------------------------------

@pytest.mark.parametrize("network_name", NETWORKS)
@pytest.mark.parametrize("d", ALL_D)
class TestSimpleTrue:
    def test_no_self_loops(self, network_name, d):
        """Check that the output for simple=True has no self-loops."""
        rand, _ = rand_cached(network_name, d, True)
        sl, _ = is_simple(rand)
        assert sl == 0, f"{network_name} d={d}: {sl} self-loops found"

    def test_no_multi_edges(self, network_name, d):
        """Check that the output for simple=True has no multi-edges."""
        rand, _ = rand_cached(network_name, d, True)
        _, me = is_simple(rand)
        assert me == 0, f"{network_name} d={d}: {me} multi-edges found"


# -----------------------------------------------------------------------
# Randomization: degrees preserved (d >= 1)
# -----------------------------------------------------------------------

@pytest.mark.parametrize("network_name", NETWORKS)
@pytest.mark.parametrize("d,simple", [(1, True), (1.5, True), (2, True), (2.1, True), (2.5, True),
                                      (1, False), (2, False)])
class TestDegreeDistPreserved:
    def test_degree_dist_l1_zero(self, network_name, d, simple):
        """Check that compare() finds the degree distribution of the input in the output."""
        edges, _ = load_network(network_name)
        rand, _ = rand_cached(network_name, d, simple)
        result = dk_series.compare(edges, rand, verbose=False)
        assert result["degree_dist_l1"] == pytest.approx(0.0, abs=1e-9), \
            f"{network_name} d={d}: degree dist L1 = {result['degree_dist_l1']}"

    def test_node_degrees_equal(self, network_name, d, simple):
        """Check that every node keeps its degree."""
        edges, node_map = load_network(network_name)
        rand, _ = rand_cached(network_name, d, simple)
        N = len(node_map)
        assert np.array_equal(node_degrees(rand, N), node_degrees(edges, N))


# -----------------------------------------------------------------------
# Randomization: joint degree matrix preserved (d = 2, 2.1, 2.5)
# -----------------------------------------------------------------------

@pytest.mark.parametrize("network_name", NETWORKS)
@pytest.mark.parametrize("d,simple", [(2, True), (2.1, True), (2.5, True), (2, False)])
class TestJDMPreserved:
    def test_jdm_l1_zero(self, network_name, d, simple):
        """Check that compare() finds the joint degree distribution of the input in the output."""
        edges, _ = load_network(network_name)
        rand, _ = rand_cached(network_name, d, simple)
        result = dk_series.compare(edges, rand, verbose=False)
        assert result["jdm_l1"] == pytest.approx(0.0, abs=1e-9), \
            f"{network_name} d={d}: JDM L1 = {result['jdm_l1']}"

    def test_jdm_counts_equal(self, network_name, d, simple):
        """Check that the number of edges between every pair of degree classes is kept."""
        edges, node_map = load_network(network_name)
        rand, _ = rand_cached(network_name, d, simple)
        N = len(node_map)
        assert jdm_counts(rand, N) == jdm_counts(edges, N)


# -----------------------------------------------------------------------
# Reproducibility (karate only: seed behavior)
# -----------------------------------------------------------------------

@pytest.mark.parametrize("d,simple", D_SIMPLE)
class TestReproducibility:
    def test_same_seed_same_result(self, karate, d, simple):
        """Check that the same seed gives the same output."""
        edges, _ = karate
        r1 = dk_series.randomize(edges, d=d, seed=42, simple=simple)
        r2 = dk_series.randomize(edges, d=d, seed=42, simple=simple)
        assert np.array_equal(r1, r2), f"d={d} simple={simple}: different results with same seed"

    def test_different_seed_different_result(self, d, simple):
        """Check that different seeds give different outputs."""
        r1, _ = rand_cached("karate", d, simple, seed=0)
        r2, _ = rand_cached("karate", d, simple, seed=1)
        assert not np.array_equal(r1, r2), f"d={d} simple={simple}: same result with different seeds"


def test_generator_as_seed(karate):
    """Check that a numpy Generator passed as seed is used as the source of random numbers."""
    edges, _ = karate
    r1 = dk_series.randomize(edges, d=2, seed=np.random.default_rng(5))
    r2 = dk_series.randomize(edges, d=2, seed=5)
    assert np.array_equal(r1, r2)


# -----------------------------------------------------------------------
# num > 1
# -----------------------------------------------------------------------

class TestNumArg:
    @pytest.mark.parametrize("d", ALL_D)
    def test_num_returns_list(self, karate, d):
        """Check that num > 1 returns a list of num edge arrays."""
        edges, _ = karate
        result = dk_series.randomize(edges, d=d, seed=0, num=3, rewiring_coeff=5)
        assert isinstance(result, list)
        assert len(result) == 3
        for r in result:
            assert isinstance(r, np.ndarray) and r.shape == edges.shape

    @pytest.mark.parametrize("d", ALL_D)
    def test_num_1_returns_array(self, karate, d):
        """Check that num=1 returns one edge array."""
        edges, _ = karate
        result = dk_series.randomize(edges, d=d, seed=0, num=1, rewiring_coeff=5)
        assert isinstance(result, np.ndarray)

    @pytest.mark.parametrize("d", ALL_D)
    def test_num_1_equals_first_sample(self, karate, d):
        """Check that num=1 gives the first of the samples drawn with num > 1 and the same seed."""
        edges, _ = karate
        r1 = dk_series.randomize(edges, d=d, seed=7, rewiring_coeff=5)
        r3 = dk_series.randomize(edges, d=d, seed=7, num=3, rewiring_coeff=5)
        assert np.array_equal(r1, r3[0])
        assert not np.array_equal(r3[0], r3[1])

    @pytest.mark.parametrize("d,sampler", [(1, randomize_d1_exact), (2, randomize_d2_exact)])
    def test_no_seed_drawn_without_mixing_attempts(self, karate, d, sampler):
        """Check that with floor(mixing_coeff x M) = 0 no seed is drawn after the exact sampler (num=2)."""
        edges, node_map = karate
        N = len(node_map)
        deg = node_degrees(edges, N).astype(np.int64)
        rng = np.random.default_rng(5)
        expected = [sampler(N, edges.astype(np.int64), deg, rng)[0] for _ in range(2)]
        out = dk_series.randomize(edges, d=d, seed=5, mixing_coeff=0, num=2)
        assert np.array_equal(out[0], expected[0]) and np.array_equal(out[1], expected[1])

    @pytest.mark.parametrize("d,mixed", [(1.5, randomize_d1_mixed), (2.1, randomize_d2_mixed),
                                         (2.5, randomize_d2_mixed)])
    def test_rewiring_seed_drawn_without_rewiring_attempts(self, karate, d, mixed):
        """Check that with rewiring_coeff=0 the seed of the rewiring is still drawn (both samples of num=2)."""
        edges, node_map = karate
        N = len(node_map)
        deg = node_degrees(edges, N).astype(np.int64)
        rng = np.random.default_rng(5)
        expected = []
        for _ in range(2):
            expected.append(mixed(N, edges.astype(np.int64), deg, rng)[0])
            rng.integers(0, 2**31)  # seed of the rewiring
        out = dk_series.randomize(edges, d=d, seed=5, rewiring_coeff=0, num=2)
        assert np.array_equal(out[0], expected[0]) and np.array_equal(out[1], expected[1])


# -----------------------------------------------------------------------
# Input validation of randomize()
# -----------------------------------------------------------------------

class TestInputValidation:
    @pytest.mark.parametrize("d", ["2", "2.1", True, False, np.bool_(True), None, 3, -1, 0.5, 1.25,
                                   2.2, 2.11, 2.0999, 2.4999, float("nan"), 1 + 0j, [1],
                                   np.float32(2.0999), np.float16(2.11)])
    def test_invalid_d(self, d):
        """Check that d other than 0, 1, 1.5, 2, 2.1, 2.5, including bool and non-numbers, raises ValueError."""
        msg = f"d must be one of 0, 1, 1.5, 2, 2.1, 2.5; got {d!r}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=d, seed=0)

    @pytest.mark.parametrize("d,expected", [(np.int64(2), 2), (2.0, 2), (np.float64(2.5), 2.5),
                                            (np.float64(2.1), 2.1), (np.float32(1.5), 1.5),
                                            (np.int32(0), 0), (np.uint8(1), 1)])
    def test_numeric_types_of_d(self, d, expected):
        """Check that int, float and NumPy values of d equal to an allowed value are accepted."""
        r1 = dk_series.randomize(HEXAGON_CHORD, d=d, seed=3, rewiring_coeff=5)
        r2 = dk_series.randomize(HEXAGON_CHORD, d=expected, seed=3, rewiring_coeff=5)
        assert np.array_equal(r1, r2)

    @pytest.mark.parametrize("d", [np.float32(2.1), np.float16(2.1)])
    def test_reduced_precision_2_1_selects_d21(self, karate, capsys, d):
        """Check that np.float32(2.1) and np.float16(2.1), which differ from 2.1 in float64, select d=2.1: a
        NumPy floating-point d is compared with the allowed values rounded to its precision, with NumPy 1 as
        with NumPy 2."""
        assert float(d) != 2.1
        edges, _ = karate
        out, info = dk_series.randomize(edges, d=d, seed=0, rewiring_coeff=5, return_info=True,
                                        verbose=True)
        assert capsys.readouterr().out.splitlines()[0] == "--- Randomization 1/1 (d=2.1) ---"
        expected, expected_info = dk_series.randomize(edges, d=2.1, seed=0, rewiring_coeff=5,
                                                      return_info=True)
        assert np.array_equal(out, expected) and info == expected_info

    @pytest.mark.parametrize("num", [1.0, 2.5, "2", True, np.bool_(True), None])
    def test_num_type(self, num):
        """Check that num that is not an integer raises TypeError."""
        with pytest.raises(TypeError, match=re.escape(f"num must be an integer; got {num!r}")):
            dk_series.randomize(HEXAGON_CHORD, d=1, seed=0, num=num)

    @pytest.mark.parametrize("num", [0, -1, np.int64(0)])
    def test_num_value(self, num):
        """Check that num < 1 raises ValueError."""
        with pytest.raises(ValueError, match=re.escape(f"num must be at least 1; got {num!r}")):
            dk_series.randomize(HEXAGON_CHORD, d=1, seed=0, num=num)

    def test_num_numpy_integer(self):
        """Check that num can be a NumPy integer."""
        result = dk_series.randomize(HEXAGON_CHORD, d=1, seed=0, num=np.int64(2))
        assert isinstance(result, list) and len(result) == 2

    @pytest.mark.parametrize("method", ["Greedy", "sa", "", None, 0])
    def test_invalid_method(self, method):
        """Check that a method other than 'greedy', 'strict' and 'annealing' raises ValueError."""
        msg = f"method must be one of 'greedy', 'strict', 'annealing'; got {method!r}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=2.5, seed=0, method=method)

    @pytest.mark.parametrize("tol", ["0.1", True, np.bool_(False), [0.1]])
    def test_tol_type(self, tol):
        """Check that tol that is neither None nor a real number raises TypeError."""
        msg = f"tol must be None or a non-negative finite number; got {tol!r}"
        with pytest.raises(TypeError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=2.5, seed=0, tol=tol)

    @pytest.mark.parametrize("tol", [-0.1, -1, float("nan"), float("inf"), np.float64(-1e-9)])
    def test_tol_value(self, tol):
        """Check that a negative, nan or infinite tol raises ValueError."""
        msg = f"tol must be None or a non-negative finite number; got {tol!r}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=2.5, seed=0, tol=tol)

    @pytest.mark.parametrize("name", ["rewiring_coeff", "mixing_coeff"])
    @pytest.mark.parametrize("value", ["500", True, None, [1]])
    def test_coeff_type(self, name, value):
        """Check that a coefficient that is not a real number raises TypeError."""
        msg = f"{name} must be a non-negative finite number; got {value!r}"
        with pytest.raises(TypeError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=2.5, seed=0, **{name: value})

    @pytest.mark.parametrize("name", ["rewiring_coeff", "mixing_coeff"])
    @pytest.mark.parametrize("value", [-1, -0.5, float("nan"), float("inf")])
    def test_coeff_value(self, name, value):
        """Check that a negative, nan or infinite coefficient raises ValueError."""
        msg = f"{name} must be a non-negative finite number; got {value!r}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=2.5, seed=0, **{name: value})

    @pytest.mark.parametrize("d", [2.1, 2.5])
    @pytest.mark.parametrize("kwargs", [
        dict(tol=None), dict(tol=0), dict(tol=np.float64(0.5)), dict(tol=np.int64(1)),
        dict(rewiring_coeff=0), dict(rewiring_coeff=1.5), dict(rewiring_coeff=np.int64(3)),
        dict(mixing_coeff=0.0), dict(mixing_coeff=np.float64(0.25)),
        dict(method="strict"), dict(method="annealing"),
    ])
    def test_valid_options_accepted(self, d, kwargs):
        """Check that valid values of method, tol and the coefficients are accepted."""
        rand = dk_series.randomize(HEXAGON_CHORD, d=d, seed=0, **kwargs)
        assert rand.shape == HEXAGON_CHORD.shape

    @pytest.mark.parametrize("d,simple,kwargs", [
        (0, True, dict(method="strict", tol=0.5, mixing_coeff=0, rewiring_coeff=0)),
        (0, False, dict(method="annealing", tol=0, mixing_coeff=3, rewiring_coeff=1.5)),
        (1, False, dict(method="annealing", tol=0.1, mixing_coeff=0, rewiring_coeff=7)),
        (1, True, dict(method="strict", tol=0.5, rewiring_coeff=0)),
        (2, True, dict(method="annealing", tol=0, rewiring_coeff=3.5)),
        (2, False, dict(method="strict", tol=1, mixing_coeff=0.5, rewiring_coeff=0)),
    ])
    def test_unused_arguments_are_ignored(self, karate, d, simple, kwargs):
        """Check that arguments that the given d does not use leave the output unchanged."""
        edges, _ = karate
        r1 = dk_series.randomize(edges, d=d, simple=simple, seed=4, **kwargs)
        r2 = dk_series.randomize(edges, d=d, simple=simple, seed=4)
        assert np.array_equal(r1, r2)

    @pytest.mark.parametrize("kwargs", [dict(tol=-1), dict(method="x"), dict(mixing_coeff=-1),
                                        dict(rewiring_coeff=float("nan"))])
    def test_unused_arguments_are_checked(self, kwargs):
        """Check that arguments are checked also for a d that does not use them."""
        with pytest.raises(ValueError):
            dk_series.randomize(HEXAGON_CHORD, d=0, seed=0, **kwargs)

    @pytest.mark.parametrize("edges", [np.array([0, 1, 2]), np.zeros((3, 3), dtype=np.int64),
                                       np.zeros((2, 2, 2), dtype=np.int64),
                                       [[0, 1, 2], [1, 2, 3]], []])
    def test_edges_shape(self, edges):
        """Check that edges not of shape (M, 2) raise ValueError."""
        shape = np.asarray(edges).shape
        msg = f"edges must be an array of shape (M, 2); got an array of shape {shape}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(edges, d=1, seed=0)

    def test_edges_empty(self):
        """Check that an edge array without rows raises ValueError."""
        with pytest.raises(ValueError, match=re.escape("edges must contain at least one edge")):
            dk_series.randomize(np.empty((0, 2), dtype=np.int64), d=1, seed=0)

    @pytest.mark.parametrize("edges", [np.array([[0.0, 1.0], [1.0, 2.0]]),
                                       np.array([[True, False], [False, True]]),
                                       np.array([[0, 1], [1, 2]], dtype=object),
                                       np.array([["0", "1"], ["1", "2"]])])
    def test_edges_dtype(self, edges):
        """Check that edges of a non-integer dtype raise TypeError with a hint to convert them."""
        msg = (f"edges must contain integer node indices; got dtype {edges.dtype}. If the values "
               "are integers, convert them with edges.astype(np.int64).")
        with pytest.raises(TypeError, match=re.escape(msg)):
            dk_series.randomize(edges, d=1, seed=0)

    def test_edges_negative(self):
        """Check that a negative node index raises ValueError."""
        msg = "edges must contain non-negative node indices; got -2"
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(np.array([[0, 1], [1, -2]]), d=1, seed=0)

    def test_edges_uint64_beyond_int64(self):
        """Check that a uint64 node index above the int64 range raises ValueError."""
        edges = np.array([[0, 1], [1, 2**64 - 1]], dtype=np.uint64)
        msg = (f"edges must contain node indices at most {2**63 - 1}; "
               f"got {2**64 - 1}")
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(edges, d=1, seed=0)

    @pytest.mark.parametrize("simple", [True, False])
    @pytest.mark.parametrize("big", [2**62, 2**63 - 1])
    def test_d0_large_node_index(self, simple, big):
        """Check that d = 0 handles a node index near the int64 limit without arrays of size N."""
        edges = np.array([[0, big], [1, 2]], dtype=np.int64)
        out = dk_series.randomize(edges, d=0, seed=0, simple=simple)
        assert out.dtype == np.int64 and out.shape == (2, 2)
        assert out.min() >= 0 and out.max() <= big

    @pytest.mark.parametrize("name,value", [("rewiring_coeff", 1e20), ("mixing_coeff", 10**17),
                                            ("rewiring_coeff", 10**400)])
    def test_coeff_too_large(self, name, value):
        """Check that a coefficient whose number of attempts does not fit in 64 bits raises ValueError."""
        M = len(HEXAGON_CHORD)
        msg = (f"{name} is too large for this graph: {name} * M must be at most "
               f"{_core._MAX_COUNT}; got {name}={value!r} with M={M}")
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=2.5, seed=0, **{name: value})

    def test_tol_beyond_float_range(self):
        """Check that an integer tol too large to convert to float raises ValueError."""
        tol = 10**400
        msg = f"tol must be None or a non-negative finite number; got {tol!r}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=2.5, seed=0, tol=tol)

    @pytest.mark.parametrize("convert", [lambda e: e.tolist(), lambda e: [tuple(r) for r in e.tolist()],
                                         lambda e: e.astype(np.int32), lambda e: e.astype(np.uint8)])
    def test_edges_list_and_integer_dtypes(self, convert):
        """Check that lists and other integer dtypes give the same output as an int64 array."""
        r1 = dk_series.randomize(convert(HEXAGON_CHORD), d=2, seed=0)
        r2 = dk_series.randomize(HEXAGON_CHORD, d=2, seed=0)
        assert np.array_equal(r1, r2)

    @pytest.mark.parametrize("d", ALL_D)
    def test_input_array_not_modified(self, d):
        """Check that randomize() does not modify the array passed as edges."""
        edges = HEXAGON_CHORD.astype(np.int32)
        before = edges.copy()
        dk_series.randomize(edges, d=d, seed=0, rewiring_coeff=5)
        assert edges.dtype == np.int32
        assert np.array_equal(edges, before)

    def test_checks_run_in_order(self):
        """Check that the arguments are checked in the order d, num, method, tol, coefficients, edges, d with simple."""
        bad = np.array([[0.5, 1.0]])
        with pytest.raises(ValueError, match="^d must be"):
            dk_series.randomize(bad, d=7, num=0, method="x", tol=-1, rewiring_coeff=-1)
        with pytest.raises(ValueError, match="^num must be"):
            dk_series.randomize(bad, d=1, num=0, method="x", tol=-1, rewiring_coeff=-1)
        with pytest.raises(ValueError, match="^method must be"):
            dk_series.randomize(bad, d=1, method="x", tol=-1, rewiring_coeff=-1)
        with pytest.raises(ValueError, match="^tol must be"):
            dk_series.randomize(bad, d=1, tol=-1, rewiring_coeff=-1)
        with pytest.raises(ValueError, match="^rewiring_coeff must be"):
            dk_series.randomize(bad, d=1, rewiring_coeff=-1)
        with pytest.raises(TypeError, match="^edges must contain integer"):
            dk_series.randomize(bad, d=1.5, simple=False)
        with pytest.raises(ValueError, match="^d=1.5, d=2.1 and d=2.5 support only simple=True"):
            dk_series.randomize(np.array([(0, 1), (0, 1)]), d=1.5, simple=False)

    def test_invalid_input_prints_nothing(self, capsys):
        """Check that invalid arguments raise before anything is printed."""
        with pytest.raises(ValueError):
            dk_series.randomize(HEXAGON_CHORD, d=1, num=0, verbose=True)
        with pytest.raises(ValueError):
            dk_series.randomize(HEXAGON_CHORD, d=1.5, simple=False, verbose=True)
        with pytest.raises(ValueError):
            dk_series.randomize(HEXAGON_CHORD, d=2.1, simple=False, verbose=True)
        with pytest.raises(ValueError):
            dk_series.randomize(np.vstack([HEXAGON_CHORD, [(0, 1)]]), d=2, verbose=True)
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("d", [1.5, 2.1, 2.5, np.float64(2.1), np.float64(2.5)])
    @pytest.mark.parametrize("simple", [False, 0])
    def test_rewiring_d_reject_simple_false(self, karate, d, simple):
        """Check that d=1.5, d=2.1 and d=2.5 with simple=False raise ValueError."""
        edges, _ = karate
        msg = ("d=1.5, d=2.1 and d=2.5 support only simple=True, because the rewiring toward "
               "the clustering coefficients (c(k) for d=1.5 and d=2.5, the average clustering "
               "coefficient for d=2.1) is implemented for simple graphs.")
        with pytest.raises(ValueError, match=re.escape(msg)):
            dk_series.randomize(edges, d=d, seed=0, simple=simple)

    def test_output_size_check(self, monkeypatch):
        """Check the RuntimeError raised when a sampler returns a different number of edges than the input."""
        def short_output(N, M, rng, simple=False):
            return np.zeros((M - 1, 2), dtype=np.int64)

        # randomize() looks up randomize_d0 in one of these two modules
        monkeypatch.setattr(_core, "randomize_d0", short_output)
        monkeypatch.setattr(dk_series, "randomize_d0", short_output, raising=False)
        M = len(HEXAGON_CHORD)
        msg = (f"Internal error: the output has shape ({M - 1}, 2), but the input has "
               f"shape ({M}, 2).")
        with pytest.raises(RuntimeError, match=re.escape(msg)):
            dk_series.randomize(HEXAGON_CHORD, d=0, seed=0)


# -----------------------------------------------------------------------
# simple=True requires a simple graph as input
# -----------------------------------------------------------------------

# extra rows added to HEXAGON_CHORD -> (rows, self-loops, duplicate edges)
NON_SIMPLE_INPUTS = {
    "self_loop": ([(2, 2)], 1, 0),
    "duplicate": ([(0, 1)], 0, 1),
    "reversed_pair": ([(1, 0)], 0, 1),
    "mixed": ([(2, 2), (4, 4), (1, 0), (0, 1), (3, 4)], 2, 3),
    # a repeated self-loop counts as two self-loops and not as a duplicate edge
    "repeated_self_loop": ([(2, 2), (2, 2), (1, 0)], 2, 1),
}


def non_simple_input(case):
    extra, _, _ = NON_SIMPLE_INPUTS[case]
    return np.vstack([HEXAGON_CHORD, np.array(extra, dtype=np.int64)])


class TestSimpleInputCheck:
    @pytest.mark.parametrize("case", list(NON_SIMPLE_INPUTS))
    @pytest.mark.parametrize("d", ALL_D)
    def test_rejects_non_simple_input(self, case, d):
        """Check the ValueError for a non-simple input with simple=True: counts, removal expression, hint."""
        _, loops, dups = NON_SIMPLE_INPUTS[case]
        with pytest.raises(ValueError) as excinfo:
            dk_series.randomize(non_simple_input(case), d=d, seed=0)
        msg = str(excinfo.value)
        assert msg.startswith(f"The input is not a simple graph: it contains {loops} self-loop(s) "
                              f"and {dups} duplicate edge(s)")
        assert "'u v' and 'v u' count as the same edge" in msg
        assert "simple=True requires a simple graph as input" in msg
        assert "edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)" in msg
        hint = "To treat the input as a multigraph instead, pass simple=False."
        if d in (0, 1, 2):
            assert "\n" + hint in msg
        else:
            assert "simple=False" not in msg

    @pytest.mark.parametrize("d", [2, 2.1, 2.5])
    def test_message_in_full(self, d):
        """Check the whole message for a non-simple input, with the hint line for d=2 and without it for d=2.1
        and d=2.5."""
        expected = (
            "The input is not a simple graph: it contains 2 self-loop(s) and 1 duplicate edge(s) "
            "(an edge listed more than once; 'u v' and 'v u' count as the same edge). simple=True "
            "requires a simple graph as input. To remove them, use\n"
            "    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)")
        if d == 2:
            expected += "\nTo treat the input as a multigraph instead, pass simple=False."
        with pytest.raises(ValueError) as excinfo:
            dk_series.randomize(non_simple_input("repeated_self_loop"), d=d, seed=0)
        assert str(excinfo.value) == expected

    @pytest.mark.parametrize("case", list(NON_SIMPLE_INPUTS))
    @pytest.mark.parametrize("d", ALL_D)
    def test_removal_expression_gives_valid_input(self, case, d):
        """Check that the input cleaned with the expression in the message is accepted."""
        edges = non_simple_input(case)
        edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
        assert len(edges) == len(HEXAGON_CHORD)
        assert edge_set(edges) == edge_set(HEXAGON_CHORD)
        rand = dk_series.randomize(edges, d=d, seed=0, rewiring_coeff=5)
        assert rand.shape == edges.shape


# -----------------------------------------------------------------------
# simple=False: multigraph input (d = 0, 1, 2)
# -----------------------------------------------------------------------

# A multigraph with a repeated edge, a reversed duplicate and a self-loop
MULTIGRAPH = np.array([(0, 1), (0, 1), (1, 0), (1, 2), (2, 2), (2, 3), (3, 0), (1, 3)],
                      dtype=np.int64)


class TestMultigraphInput:
    @pytest.mark.parametrize("seed", range(5))
    def test_d0_keeps_edge_count(self, seed):
        """Check that d=0 with simple=False accepts a multigraph and keeps the number of edges."""
        rand = dk_series.randomize(MULTIGRAPH, d=0, seed=seed, simple=False)
        assert rand.shape == MULTIGRAPH.shape
        assert rand.min() >= 0 and rand.max() <= 3

    @pytest.mark.parametrize("seed", range(5))
    def test_d1_keeps_degrees(self, seed):
        """Check that d=1 with simple=False accepts a multigraph and keeps the degree of every node."""
        rand = dk_series.randomize(MULTIGRAPH, d=1, seed=seed, simple=False)
        assert rand.shape == MULTIGRAPH.shape
        assert np.array_equal(node_degrees(rand, 4), node_degrees(MULTIGRAPH, 4))

    @pytest.mark.parametrize("seed", range(5))
    def test_d2_keeps_jdm_with_multiplicity(self, seed):
        """Check that d=2 with simple=False keeps the joint degree matrix counted with multiplicity."""
        rand = dk_series.randomize(MULTIGRAPH, d=2, seed=seed, simple=False)
        assert rand.shape == MULTIGRAPH.shape
        assert np.array_equal(node_degrees(rand, 4), node_degrees(MULTIGRAPH, 4))
        assert jdm_counts(rand, 4) == jdm_counts(MULTIGRAPH, 4)
        assert dk_series.compare(MULTIGRAPH, rand, verbose=False)["jdm_l1"] == pytest.approx(0.0, abs=1e-12)


# -----------------------------------------------------------------------
# return_info and the info dict
# -----------------------------------------------------------------------

class TestReturnInfo:
    @pytest.mark.parametrize("d,simple", D_SIMPLE)
    def test_info_keys(self, d, simple):
        """Check that info has the six documented keys and no other key."""
        _, info = rand_cached("karate", d, simple)
        assert set(info) == INFO_KEYS

    @pytest.mark.parametrize("d,simple", D_SIMPLE)
    def test_same_edges_as_without_info(self, karate, d, simple):
        """Check that return_info=True returns the same edges as return_info=False."""
        edges, _ = karate
        r1 = dk_series.randomize(edges, d=d, seed=0, simple=simple)
        r2, _ = rand_cached("karate", d, simple)
        assert np.array_equal(r1, r2)

    @pytest.mark.parametrize("d", ALL_D)
    def test_return_types(self, karate, d):
        """Check the return values with return_info=True for num=1 and num > 1."""
        edges, _ = karate
        result = dk_series.randomize(edges, d=d, seed=0, rewiring_coeff=5, return_info=True)
        assert isinstance(result, tuple) and len(result) == 2
        rand, info = result
        assert isinstance(rand, np.ndarray) and rand.shape == edges.shape
        assert isinstance(info, dict) and set(info) == INFO_KEYS
        rand_list, info_list = dk_series.randomize(edges, d=d, seed=0, num=3, rewiring_coeff=5,
                                                   return_info=True)
        assert isinstance(rand_list, list) and isinstance(info_list, list)
        assert len(rand_list) == len(info_list) == 3
        for r, i in zip(rand_list, info_list):
            assert isinstance(r, np.ndarray) and r.shape == edges.shape
            assert isinstance(i, dict) and set(i) == INFO_KEYS
        assert np.array_equal(rand_list[0], rand)
        assert info_list[0] == info

    @pytest.mark.parametrize("d,simple", [(0, True), (0, False), (1, False), (2, False)])
    def test_info_without_swaps_is_none(self, d, simple):
        """Check that every value in info is None for d=0 and for simple=False."""
        _, info = rand_cached("karate", d, simple)
        assert all(v is None for v in info.values())

    @pytest.mark.parametrize("network_name", NETWORKS)
    @pytest.mark.parametrize("d", [1, 2])
    def test_info_mixing(self, network_name, d):
        """Check info for d=1 and d=2: mixing_coeff x M swap attempts, no distances and no log_weight."""
        edges, _ = load_network(network_name)
        _, info = rand_cached(network_name, d, True)
        assert info["initial_distance"] is None and info["final_distance"] is None
        assert info["stop_reason"] == "max_attempts"
        assert isinstance(info["n_attempts"], int) and info["n_attempts"] == 100 * len(edges)
        assert isinstance(info["n_accepted"], int)
        assert 0 < info["n_accepted"] <= info["n_attempts"]
        assert info["log_weight"] is None

    @pytest.mark.parametrize("network_name", NETWORKS)
    @pytest.mark.parametrize("d", REWIRING_D)
    def test_info_rewiring(self, network_name, d):
        """Check info for d=1.5, d=2.1 and d=2.5: distances and counts of the rewiring stage."""
        edges, _ = load_network(network_name)
        _, info = rand_cached(network_name, d, True)
        R = 500 * len(edges)
        assert info["stop_reason"] in STOP_REASONS
        assert isinstance(info["n_attempts"], int) and isinstance(info["n_accepted"], int)
        assert 0 <= info["n_accepted"] <= info["n_attempts"] <= R
        # greedy without tol stops only when R attempts have been made
        assert info["stop_reason"] == "max_attempts" and info["n_attempts"] == R
        assert isinstance(info["initial_distance"], float)
        assert isinstance(info["final_distance"], float)
        assert 0.0 <= info["final_distance"] <= info["initial_distance"]
        assert info["log_weight"] is None


# -----------------------------------------------------------------------
# mixing_coeff (d = 1, 2 with simple=True)
# -----------------------------------------------------------------------

class TestMixingCoeff:
    @pytest.mark.parametrize("d", [1, 2])
    @pytest.mark.parametrize("mixing_coeff", [0, 0.0, 0.01])
    def test_no_attempts_returns_exact_sampler_output(self, karate, d, mixing_coeff):
        """Check that with floor(mixing_coeff x M) = 0 the output and log_weight are those of the exact sampler."""
        edges, node_map = karate
        N = len(node_map)
        out, info = dk_series.randomize(edges, d=d, seed=11, mixing_coeff=mixing_coeff,
                                        return_info=True)
        sampler = randomize_d1_exact if d == 1 else randomize_d2_exact
        ref, log_weight = sampler(N, edges.astype(np.int64), node_degrees(edges, N).astype(np.int64),
                                  np.random.default_rng(11))
        assert np.array_equal(out, ref)
        assert isinstance(info["log_weight"], float) and math.isfinite(info["log_weight"])
        assert info["log_weight"] == log_weight
        assert info["stop_reason"] == "max_attempts"
        assert info["n_attempts"] == 0 and info["n_accepted"] == 0
        assert info["initial_distance"] is None and info["final_distance"] is None

    @pytest.mark.parametrize("d", [1, 2])
    @pytest.mark.parametrize("mixing_coeff", [0.5, 1, 100])
    def test_mixing_keeps_constraints(self, karate, d, mixing_coeff):
        """Check that the swaps keep the degrees (and the JDM for d=2) and a simple graph, without log_weight."""
        edges, node_map = karate
        N = len(node_map)
        out, info = dk_series.randomize(edges, d=d, seed=11, mixing_coeff=mixing_coeff,
                                        return_info=True)
        assert info["log_weight"] is None
        assert info["n_attempts"] == math.floor(mixing_coeff * len(edges))
        assert is_simple(out) == (0, 0)
        assert np.array_equal(node_degrees(out, N), node_degrees(edges, N))
        if d == 2:
            assert jdm_counts(out, N) == jdm_counts(edges, N)

    def test_attempts_are_exact_for_decimal_coefficients(self):
        """Check that the numbers of attempts of the mixing, of the rewiring and inside the band are
        floor(coeff x M) computed exactly (0.29 x 100 = 29)."""
        cycle = np.array([(i, (i + 1) % 100) for i in range(100)], dtype=np.int64)
        assert math.floor(0.29 * 100) == 28  # the float product is slightly below 29
        _, info = dk_series.randomize(cycle, d=1, seed=0, mixing_coeff=0.29, return_info=True)
        assert info["n_attempts"] == 29
        _, info = dk_series.randomize(cycle, d=1.5, seed=0, rewiring_coeff=0.29, return_info=True)
        assert info["stop_reason"] == "max_attempts" and info["n_attempts"] == 29
        # tol=1e9 holds every graph with the degrees of C50 (100 edges), so the rewiring
        # starts inside the band and makes floor(mixing_coeff x M) attempts there
        _, info = dk_series.randomize(C50, d=1.5, seed=0, tol=1e9, mixing_coeff=0.29,
                                      rewiring_coeff=1, return_info=True)
        assert info["stop_reason"] == "tolerance" and info["n_attempts"] == 29

    @pytest.mark.parametrize("coeff", [0.29, np.float64(0.29), np.float32(0.29), np.float16(0.29)])
    def test_attempts_for_numpy_floating_coefficients(self, coeff):
        """Check that a NumPy floating-point coefficient is taken as the decimal it represents."""
        assert _core._count(coeff, 100) == 29
        assert _core._count(np.float32(0.7), 10) == 7

    @pytest.mark.parametrize("d", REWIRING_D)
    def test_no_log_weight_for_rewiring(self, karate, d):
        """Check that d=1.5, d=2.1 and d=2.5 return no log_weight, also with mixing_coeff=0."""
        edges, _ = karate
        _, info = dk_series.randomize(edges, d=d, seed=0, mixing_coeff=0, rewiring_coeff=5,
                                      return_info=True)
        assert info["log_weight"] is None
        assert info["n_attempts"] == 5 * len(edges)


# -----------------------------------------------------------------------
# Exact samplers and internal functions
# -----------------------------------------------------------------------

def gnp_edges(n, p, seed):
    """Edges of a G(n, p) random graph, drawn with NumPy."""
    rng = np.random.default_rng(seed)
    iu, ju = np.triu_indices(n, 1)
    keep = rng.random(len(iu)) < p
    return np.stack([iu[keep], ju[keep]], axis=1).astype(np.int64)


def uniform_degree_sequence(n, seed):
    """A graphical degree sequence with degrees drawn uniformly from 1..n-1."""
    rng = np.random.default_rng(seed)
    while True:
        seq = rng.integers(1, n, size=n).astype(np.int64)
        if is_graphical(seq):
            return seq


class TestExactSamplers:
    # [4, 4, 2, 2, 1, 1] is an example that exercises the star-constrained test
    @pytest.mark.parametrize("deg", [[4, 4, 2, 2, 1, 1], [6, 6, 6, 3, 3, 3, 2, 1],
                                     [6, 6, 5, 5, 4, 4, 2, 2, 1, 1]])
    def test_d1_exact_small_sequences(self, deg):
        """Check that randomize_d1_exact returns a simple graph with the given degrees for 300 seeds."""
        deg = np.array(deg, dtype=np.int64)
        N = len(deg)
        assert is_graphical(deg)
        for seed in range(300):
            out, log_weight = randomize_d1_exact(N, np.empty((0, 2), dtype=np.int64), deg,
                                                 np.random.default_rng(seed))
            assert is_simple(out) == (0, 0)
            assert np.array_equal(node_degrees(out, N), deg)
            assert math.isfinite(log_weight)

    def test_d1_exact_uniform_degree_sequence(self):
        """Check randomize_d1_exact on a sequence with P(d) constant on 1..N-1 and N = 100."""
        deg = uniform_degree_sequence(100, 12345)
        for seed in range(10):
            out, log_weight = randomize_d1_exact(100, np.empty((0, 2), dtype=np.int64), deg,
                                                 np.random.default_rng(seed))
            assert is_simple(out) == (0, 0)
            assert np.array_equal(node_degrees(out, 100), deg)
            assert math.isfinite(log_weight)

    @pytest.mark.parametrize("n,p,graph_seed", [(10, 0.6, 1), (14, 0.43, 2), (12, 0.7, 3)])
    def test_exact_samplers_dense_graphs(self, n, p, graph_seed):
        """Check both exact samplers on small dense graphs for 20 seeds."""
        edges = gnp_edges(n, p, graph_seed)
        deg = node_degrees(edges, n).astype(np.int64)
        for seed in range(20):
            out1, _ = randomize_d1_exact(n, edges, deg, np.random.default_rng(seed))
            assert is_simple(out1) == (0, 0)
            assert np.array_equal(node_degrees(out1, n), deg)
            out2, _ = randomize_d2_exact(n, edges, deg, np.random.default_rng(seed))
            assert is_simple(out2) == (0, 0)
            assert jdm_counts(out2, n) == jdm_counts(edges, n)
            assert np.array_equal(node_degrees(out2, n), deg)

    @pytest.mark.parametrize("deg", [[2, 2, 1], [3, 3, 1, 1], [3, 3, 3, 1], [2, 2], [1, -1]])
    def test_d1_exact_rejects_non_graphical(self, deg):
        """Check that randomize_d1_exact raises ValueError for a degree sequence that is not graphical."""
        deg = np.array(deg, dtype=np.int64)
        msg = "The degree sequence is not graphical: no simple graph has these degrees."
        with pytest.raises(ValueError, match=re.escape(msg)):
            randomize_d1_exact(len(deg), np.empty((0, 2), dtype=np.int64), deg,
                               np.random.default_rng(0))

    def test_exact_samplers_reject_degrees_of_other_length(self):
        """Check that both exact samplers raise ValueError if degrees does not have length N."""
        triangle = np.array([(0, 1), (1, 2), (0, 2)], dtype=np.int64)
        deg = np.array([2, 2, 2], dtype=np.int64)
        with pytest.raises(ValueError, match="degrees must have length N"):
            randomize_d1_exact(4, np.empty((0, 2), dtype=np.int64), deg, np.random.default_rng(0))
        with pytest.raises(ValueError, match="degrees must have length N"):
            randomize_d2_exact(4, triangle, deg, np.random.default_rng(0))

    def test_d2_exact_rejects_negative_degree(self):
        """Check that randomize_d2_exact raises ValueError for a negative degree."""
        triangle = np.array([(0, 1), (1, 2), (0, 2)], dtype=np.int64)
        with pytest.raises(ValueError):
            randomize_d2_exact(4, triangle, np.array([2, 2, 2, -1], dtype=np.int64),
                               np.random.default_rng(0))

    @pytest.mark.parametrize("edges", [[(0, 1), (0, 1), (1, 2), (2, 3)], [(0, 1), (0, 1)]])
    def test_d2_exact_rejects_non_graphical_jdm(self, edges):
        """Check that randomize_d2_exact raises ValueError for a joint degree matrix that no simple graph has."""
        edges = np.array(edges, dtype=np.int64)
        N = int(edges.max()) + 1
        with pytest.raises(ValueError, match="joint degree matrix is not graphical"):
            randomize_d2_exact(N, edges, node_degrees(edges, N).astype(np.int64),
                               np.random.default_rng(0))

    def test_d2_exact_rejects_jdm_not_matching_degrees(self):
        """Check that randomize_d2_exact raises ValueError if the joint degree matrix does not match degrees."""
        triangle = np.array([(0, 1), (1, 2), (0, 2)], dtype=np.int64)
        with pytest.raises(ValueError, match="does not match the degrees"):
            randomize_d2_exact(3, triangle, np.array([2, 2, 1], dtype=np.int64),
                               np.random.default_rng(0))

    def test_check_jdm_graphical_odd_diagonal(self):
        """Check that an odd entry J[a, a] raises ValueError with its own message."""
        with pytest.raises(ValueError, match="must therefore be even"):
            _check_jdm_graphical({(2, 2): 3}, {2: [0, 1, 2]})

    # The RuntimeError of randomize_d1_exact for lo == 0 has no test: no input that passes its first check reaches it.

    def test_degree_spectra_infeasible(self):
        """Check that _sample_degree_spectra raises RuntimeError (r > R) for a non-graphical JDM."""
        edges = np.array([(0, 1), (0, 1)], dtype=np.int64)  # J[2, 2] = 4: two edges between two nodes
        deg = node_degrees(edges, 2).astype(np.int64)
        jdm = _compute_jdm(2, edges, deg)
        with pytest.raises(RuntimeError, match=r"\(r = \d+ > R = \d+\); the joint degree matrix is not graphical"):
            _sample_degree_spectra(deg, jdm, {2: [0, 1]}, np.random.default_rng(0))

    @pytest.mark.parametrize("deg_u,deg_v,fragment", [([2, 2], [3, 1], "No candidate is left"),
                                                      ([1], [1, 1], "Residual degrees other than 0 remain")])
    def test_bipartite_sampler_rejects_non_bigraphical(self, deg_u, deg_v, fragment):
        """Check the RuntimeError of the bipartite sampler: no candidate left, or residual degrees left."""
        with pytest.raises(RuntimeError, match=fragment + ".*not bigraphical"):
            _randomize_bipartite_exact(np.arange(len(deg_u)), np.arange(len(deg_v)),
                                       np.array(deg_u), np.array(deg_v), np.random.default_rng(0))

    def test_d0_simple_edge_limit(self):
        """Check randomize_d0 with simple=True: ValueError for M > N(N-1)/2, K_N for M = N(N-1)/2."""
        with pytest.raises(ValueError, match=re.escape("A simple graph with 4 nodes has at most 6 edges; got M = 7.")):
            randomize_d0(4, 7, np.random.default_rng(0), simple=True)
        out = randomize_d0(4, 6, np.random.default_rng(0), simple=True)
        assert edge_set(out) == set(itertools.combinations(range(4), 2))


# -----------------------------------------------------------------------
# Graphs with few or no swappable pairs of edges
# -----------------------------------------------------------------------

SMALL_GRAPHS = {
    "star": [(0, 1), (0, 2), (0, 3)],
    "triangle": [(0, 1), (1, 2), (0, 2)],
    "paw": [(0, 1), (1, 2), (0, 2), (0, 3)],
    "single_edge": [(0, 1)],
}


class TestSmallGraphs:
    @pytest.mark.parametrize("name", list(SMALL_GRAPHS))
    @pytest.mark.parametrize("d", [1, 1.5, 2, 2.1, 2.5])
    def test_returns_input_graph(self, capsys, name, d):
        """Check that graphs whose realization is unique return at once, with a warning if no pair can be swapped."""
        edges = np.array(SMALL_GRAPHS[name], dtype=np.int64)
        M = len(edges)
        with abort_after(120, capsys), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out, info = dk_series.randomize(edges, d=d, seed=0, return_info=True)
        messages = [str(w.message) for w in caught]
        assert edge_set(out) == edge_set(edges) and out.shape == edges.shape
        assert info["n_accepted"] == 0
        # floor(mixing_coeff x M) > 0, so there is no log_weight, also without any attempt
        assert info["log_weight"] is None
        if name == "paw" and d in (1, 1.5):
            # pairs exist, but every swap would create a multi-edge
            assert info["stop_reason"] == "max_attempts"
            assert info["n_attempts"] == (100 * M if d == 1 else 500 * M)
            assert messages == []
        else:
            assert info["stop_reason"] == "no_rewirable_pair"
            assert info["n_attempts"] == 0
            assert messages == [no_pair_message(d)]
            assert all(issubclass(w.category, UserWarning) for w in caught)
            # stacklevel=2: the warning points to the line that called randomize()
            assert caught[0].filename == __file__

    @pytest.mark.parametrize("name", list(SMALL_GRAPHS))
    @pytest.mark.parametrize("d", REWIRING_D)
    @pytest.mark.parametrize("mixing_coeff", [100, 0])
    def test_strict_stops_at_start(self, capsys, name, d, mixing_coeff):
        """Check 'strict' on graphs whose realization is unique: 'tolerance' before any attempt, and the
        warning of the mixing only."""
        edges = np.array(SMALL_GRAPHS[name], dtype=np.int64)
        with abort_after(120, capsys), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out, info = dk_series.randomize(edges, d=d, seed=0, method="strict",
                                            mixing_coeff=mixing_coeff, return_info=True)
        assert edge_set(out) == edge_set(edges)
        # The rewiring starts at the input itself (D = 0), and 'strict' stops
        # before it looks for swappable pairs.
        assert info["stop_reason"] == "tolerance"
        assert info["n_attempts"] == 0 and info["n_accepted"] == 0
        assert info["initial_distance"] == info["final_distance"] == 0.0
        # The mixing looks for swappable pairs only if floor(mixing_coeff x M) > 0.
        if mixing_coeff > 0 and not (name == "paw" and d == 1.5):
            assert [str(w.message) for w in caught] == [no_pair_message(d)]
            assert caught[0].filename == __file__
        else:
            assert [str(w.message) for w in caught] == []


# -----------------------------------------------------------------------
# Cap on pair draws
# -----------------------------------------------------------------------

# A star with an isolated edge: only pairs of a star edge and the isolated edge can be swapped
STAR_PLUS_EDGE = np.array([(0, 1), (0, 2), (0, 3), (4, 5)], dtype=np.int64)
# The same with 300 star edges: about 0.7% of the pair draws give a pair that can be swapped
# (about 150 draws per attempt), so the pair draws reach the cap of 100 draws per planned attempt
STAR300_PLUS_EDGE = np.array([(0, i) for i in range(1, 301)] + [(301, 302)], dtype=np.int64)


class TestDrawCap:
    @pytest.mark.parametrize("jdm", [0, 1])
    def test_pairs_that_cannot_be_swapped_are_not_counted(self, jdm):
        """Check that only pairs that can be swapped count as attempts (STAR_PLUS_EDGE: every such swap is accepted)."""
        N, deg, _, _, _ = kernel_inputs(STAR_PLUS_EDGE)
        out, n_att, n_acc, status = _numba_core.mixing_loop(N, STAR_PLUS_EDGE, deg, 4, 200, jdm, BIG)
        # A swap of a star edge and the isolated edge never creates a multi-edge, so every
        # attempt is accepted; a pair of two star edges is drawn again without being counted.
        assert (n_att, n_acc, status) == (200, 200, _numba_core.STATUS_MAX_ATTEMPTS)
        assert np.array_equal(node_degrees(out, N), deg)

    @pytest.mark.parametrize("jdm", [0, 1])
    def test_mixing_loop_stops_at_cap(self, jdm):
        """Check that mixing_loop stops with STATUS_MAX_DRAWS when max_draws pair draws have been made."""
        N, deg, _, _, _ = kernel_inputs(STAR_PLUS_EDGE)
        out, n_att, n_acc, status = _numba_core.mixing_loop(N, STAR_PLUS_EDGE, deg, 1, 1000, jdm, 10)
        assert status == _numba_core.STATUS_MAX_DRAWS == 3
        assert 0 <= n_acc <= n_att <= 10
        assert is_simple(out) == (0, 0)
        assert np.array_equal(node_degrees(out, N), deg)

    @pytest.mark.parametrize("kernel", REWIRING_KERNELS)
    @pytest.mark.parametrize("method", [_numba_core.METHOD_GREEDY, _numba_core.METHOD_ANNEALING])
    def test_rewiring_loop_stops_at_cap(self, kernel, method):
        """Check that the rewiring kernels stop with STATUS_MAX_DRAWS when max_draws pair draws have been made."""
        N, deg, k_size, coeff, tri = kernel_inputs_for(kernel, STAR_PLUS_EDGE)
        result = getattr(_numba_core, kernel)(N, STAR_PLUS_EDGE, deg, tri, coeff, k_size, 1, 1000, 10,
                                              method, -1.0, 10)
        out, _, _, _, n_att, n_acc, status = result
        assert status == _numba_core.STATUS_MAX_DRAWS
        assert 0 <= n_acc <= n_att <= 10
        assert np.array_equal(node_degrees(out, N), deg)

    @pytest.mark.parametrize("d", [1, 1.5, 2, 2.1, 2.5])
    def test_randomize_warns_at_cap(self, karate, monkeypatch, d):
        """Check the warning and the stop reason 'max_attempts' when the cap is reached (cap factor set to 0)."""
        monkeypatch.setattr(_core, "DRAW_CAP_FACTOR", 0)
        edges, node_map = karate
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out, info = dk_series.randomize(edges, d=d, seed=0, rewiring_coeff=5, return_info=True)
        assert [str(w.message) for w in caught] == [CAP_MESSAGE]
        assert issubclass(caught[0].category, UserWarning)
        # stacklevel=2: the warning points to the line that called randomize()
        assert caught[0].filename == __file__
        assert set(info) == INFO_KEYS
        assert info["stop_reason"] == "max_attempts"
        assert info["n_attempts"] == 0
        assert np.array_equal(node_degrees(out, len(node_map)), node_degrees(edges, len(node_map)))

    @pytest.mark.parametrize("d", REWIRING_D)
    @pytest.mark.parametrize("method", ["strict", "greedy"])
    def test_cap_in_the_mixing_of_the_starting_graph(self, capsys, d, method):
        """Check that d=1.5, d=2.1 and d=2.5 warn when the mixing that draws the starting graph reaches the
        cap, and that stop_reason describes the rewiring."""
        M = len(STAR300_PLUS_EDGE)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, info = dk_series.randomize(STAR300_PLUS_EDGE, d=d, seed=0, method=method,
                                          rewiring_coeff=1, return_info=True, verbose=True)
        lines = capsys.readouterr().out.splitlines()
        # one warning per sample, also when both stages reach their caps
        assert [str(w.message) for w in caught] == [CAP_MESSAGE]
        # The mixing reaches its cap before its 100 x M planned attempts; every swap of
        # this graph keeps it simple, so every attempt is accepted.
        match = re.fullmatch(r"Mixing: (\d+) swap attempts, \1 accepted \(max_attempts\)", lines[1])
        assert match and 0 < int(match.group(1)) < 100 * M
        if method == "strict":
            # no graph with these degrees has a triangle, so 'strict' stops at its start
            assert info["stop_reason"] == "tolerance"
            assert info["n_attempts"] == 0
        else:
            # the rewiring reaches its own cap before its R = M planned attempts
            assert info["stop_reason"] == "max_attempts"
            assert 0 < info["n_attempts"] < M


# -----------------------------------------------------------------------
# Rewiring (d = 1.5, 2.1, 2.5)
# -----------------------------------------------------------------------

class TestRewiring:
    @pytest.mark.parametrize("d", REWIRING_D)
    def test_two_k4_greedy_reaches_zero(self, d):
        """Check that greedy rewiring of two disjoint K4 reaches D = 0 for seeds 0 to 9."""
        for seed in range(10):
            out, info = dk_series.randomize(TWO_K4, d=d, seed=seed, return_info=True)
            assert info["final_distance"] == 0.0, f"seed {seed}: D = {info['final_distance']}"
            assert dk_series.compare(TWO_K4, out, verbose=False)[DIST_KEY[d]] == 0.0

    @pytest.mark.parametrize("d", REWIRING_D)
    def test_two_k4_strict_stops_early(self, d):
        """Check that 'strict' on two disjoint K4 stops with 'tolerance' at D = 0 before R attempts."""
        R = 500 * len(TWO_K4)
        for seed in range(10):
            _, info = dk_series.randomize(TWO_K4, d=d, seed=seed, method="strict", return_info=True)
            assert info["stop_reason"] == "tolerance"
            assert info["final_distance"] == 0.0
            assert info["n_attempts"] < R

    @pytest.mark.parametrize("d", REWIRING_D)
    @pytest.mark.parametrize("method", ["greedy", "strict", "annealing"])
    def test_methods_keep_constraints(self, karate, d, method):
        """Check that each method keeps degrees (JDM for d=2.1 and d=2.5) and simplicity; greedy and strict keep
        D from rising."""
        edges, node_map = karate
        N = len(node_map)
        out, info = rand_cached("karate", d, True, method=method, rewiring_coeff=50)
        assert is_simple(out) == (0, 0)
        assert np.array_equal(node_degrees(out, N), node_degrees(edges, N))
        if d in (2.1, 2.5):
            assert jdm_counts(out, N) == jdm_counts(edges, N)
        assert info["stop_reason"] in STOP_REASONS
        assert 0 <= info["n_accepted"] <= info["n_attempts"] <= 50 * len(edges)
        if method in ("greedy", "strict"):
            assert info["final_distance"] <= info["initial_distance"]
        distance = dk_series.compare(edges, out, verbose=False)[DIST_KEY[d]]
        assert info["final_distance"] == distance

    @pytest.mark.parametrize("d", REWIRING_D)
    @pytest.mark.parametrize("method", ["greedy", "strict", "annealing"])
    def test_methods_reproducible(self, karate, d, method):
        """Check that each method gives the same output and info for the same seed."""
        edges, _ = karate
        out1, info1 = rand_cached("karate", d, True, method=method, rewiring_coeff=50)
        out2, info2 = dk_series.randomize(edges, d=d, seed=0, method=method, rewiring_coeff=50,
                                          return_info=True)
        assert np.array_equal(out1, out2)
        assert info1 == info2

    @pytest.mark.parametrize("d", REWIRING_D)
    def test_default_method_is_annealing(self, karate, d):
        """Check that the default method is 'annealing': without method, the output and info equal those of
        method='annealing'."""
        assert inspect.signature(dk_series.randomize).parameters["method"].default == "annealing"
        edges, _ = karate
        out1, info1 = rand_cached("karate", d, True, method="annealing", rewiring_coeff=50)
        out2, info2 = dk_series.randomize(edges, d=d, seed=0, rewiring_coeff=50, return_info=True)
        assert np.array_equal(out1, out2)
        assert info1 == info2

    @pytest.mark.parametrize("network_name", NETWORKS)
    @pytest.mark.parametrize("d", REWIRING_D)
    def test_final_distance_matches_compare(self, network_name, d):
        """Check that the final D in info equals compare()['ddcc_l1'] (d=1.5 and d=2.5) or
        compare()['avg_cc_l1'] (d=2.1) exactly and is below the initial D."""
        edges, _ = load_network(network_name)
        rand, info = rand_cached(network_name, d, True)
        distance = dk_series.compare(edges, rand, verbose=False)[DIST_KEY[d]]
        assert info["final_distance"] == distance
        assert info["final_distance"] < info["initial_distance"]

    @pytest.mark.parametrize("network_name", ["karate", "dolphins"])
    @pytest.mark.parametrize("d_start,d", [(1, 1.5), (2, 2.1), (2, 2.5)])
    def test_initial_graph_is_mixed_output(self, network_name, d_start, d):
        """Check that the initial D of d=1.5 (d=2.1, d=2.5) is the D of the d=1 (d=2) output for the same seed."""
        edges, _ = load_network(network_name)
        start, _ = rand_cached(network_name, d_start, True)
        _, info = rand_cached(network_name, d, True)
        distance = dk_series.compare(edges, start, verbose=False)[DIST_KEY[d]]
        assert info["initial_distance"] == distance

    @pytest.mark.parametrize("d", REWIRING_D)
    def test_no_rewiring_attempts(self, karate, d):
        """Check that rewiring_coeff=0 makes no attempt and returns the initial graph."""
        edges, _ = karate
        out, info = dk_series.randomize(edges, d=d, seed=3, rewiring_coeff=0, return_info=True)
        start = dk_series.randomize(edges, d=START_D[d], seed=3)
        assert info["stop_reason"] == "max_attempts"
        assert info["n_attempts"] == 0 and info["n_accepted"] == 0
        assert info["final_distance"] == info["initial_distance"]
        assert np.array_equal(out, start)

    @pytest.mark.parametrize("d", REWIRING_D)
    def test_triangle_free_input(self, d):
        """Check D for an input without triangles: 0.0 for an output without triangles and inf otherwise."""
        initial = []
        for seed in range(5):
            out, info = dk_series.randomize(K33, d=d, seed=seed, return_info=True)
            assert info["initial_distance"] in (0.0, math.inf)
            initial.append(info["initial_distance"])
            assert info["final_distance"] == 0.0
            assert dk_series.compare(K33, out, verbose=False)[DIST_KEY[d]] == 0.0
        assert math.inf in initial

    # The tests below call the rewiring kernels directly, with karate as the target.

    @pytest.mark.parametrize("kernel", REWIRING_KERNELS)
    @pytest.mark.parametrize("seed", range(3))
    def test_greedy_accepts_swaps_that_keep_d(self, kernel, seed):
        """Check that 'greedy' started at the target (D = 0) accepts swaps that keep D = 0 and moves the graph."""
        edges = kernel_karate()
        N, deg, k_size, coeff, tri = kernel_inputs_for(kernel, edges)
        out, dist0, dist1, _, n_att, n_acc, status = getattr(_numba_core, kernel)(
            N, edges, deg, tri, coeff, k_size, seed, 2000, 0, _numba_core.METHOD_GREEDY, -1.0, BIG)
        assert dist0 == dist1 == 0.0
        assert (n_att, status) == (2000, _numba_core.STATUS_MAX_ATTEMPTS)
        assert n_acc > 0
        assert edge_set(out) != edge_set(edges)

    @pytest.mark.parametrize("kernel,d_start", KERNEL_START)
    @pytest.mark.parametrize("method", [_numba_core.METHOD_GREEDY, _numba_core.METHOD_STRICT])
    def test_acceptance_rule_step_by_step(self, kernel, d_start, method):
        """Check each of 300 attempts: n_accepted grows exactly when the graph changes; 'strict' accepts
        only swaps that decrease D, 'greedy' also swaps that keep it."""
        edges = kernel_karate()
        N, deg, k_size, coeff, tri = kernel_inputs_for(kernel, edges)
        start = kernel_start(d_start)
        loop = getattr(_numba_core, kernel)
        # Without tol, the first R attempts of 'greedy' and 'strict' do not depend on R, so the
        # runs with R = 0, 1, 2, ... follow one run attempt by attempt.
        prev = loop(N, start, deg, tri, coeff, k_size, 5, 0, 0, method, -1.0, BIG)
        n_kept = 0
        for R in range(1, 301):
            cur = loop(N, start, deg, tri, coeff, k_size, 5, R, 0, method, -1.0, BIG)
            assert cur[4] == R
            changed = not np.array_equal(cur[0], prev[0])
            assert cur[5] - prev[5] == int(changed)
            if not changed:
                assert cur[2] == prev[2]
            elif method == _numba_core.METHOD_STRICT:
                assert cur[2] < prev[2]
            else:
                assert cur[2] <= prev[2]
                n_kept += cur[2] == prev[2]
            prev = cur
        if method == _numba_core.METHOD_GREEDY:
            assert n_kept > 0

    @pytest.mark.parametrize("kernel", REWIRING_KERNELS)
    @pytest.mark.parametrize("seed", range(3))
    def test_annealing_moves_uphill_cools_and_restores(self, kernel, seed):
        """Check 'annealing' started at the target (D = 0): it accepts swaps that raise D, fewer of them as
        it cools, and returns to D = 0."""
        edges = kernel_karate()
        N, deg, k_size, coeff, tri = kernel_inputs_for(kernel, edges)
        loop = getattr(_numba_core, kernel)
        R = 2000
        greedy = loop(N, edges, deg, tri, coeff, k_size, seed, R, 0, _numba_core.METHOD_GREEDY,
                      -1.0, BIG)
        anneal = loop(N, edges, deg, tri, coeff, k_size, seed, R, 0, _numba_core.METHOD_ANNEALING,
                      -1.0, BIG)
        assert (anneal[4], anneal[6]) == (R, _numba_core.STATUS_MAX_ATTEMPTS)
        # 'greedy' accepts only the swaps that keep D = 0; 'annealing' also accepts swaps that
        # raise D (at least 2.6 times as many accepted swaps for seeds 0-19).
        assert anneal[5] >= 2 * greedy[5]
        # The best state (D = 0) is restored at attempt floor(0.9 R), and the greedy rule of
        # the remaining attempts keeps D = 0.
        assert anneal[2] == 0.0
        # Cooling from T0 to T0 / 1000 (karate, seeds 0-19): 9.6-13.4% (d = 1.5),
        # 14.3-19.6% (d = 2.1) and 16.1-20.1% (d = 2.5) of the attempts are accepted, against
        # more than 36% at the constant temperature T0. The bound 30% is set from these
        # observations.
        assert anneal[5] <= 0.3 * R

    @pytest.mark.parametrize("kernel", REWIRING_KERNELS)
    def test_no_swap_accepted_at_a_strict_minimum(self, kernel):
        """Check that n_accepted is 0 when every swap would create a multi-edge or raise D (two K4 started
        at D = 0, 'greedy')."""
        N, deg, k_size, coeff, tri = kernel_inputs_for(kernel, TWO_K4)
        out, dist0, dist1, _, n_att, n_acc, status = getattr(_numba_core, kernel)(
            N, TWO_K4, deg, tri, coeff, k_size, 3, 1000, 0, _numba_core.METHOD_GREEDY, -1.0, BIG)
        assert (n_att, n_acc, status) == (1000, 0, _numba_core.STATUS_MAX_ATTEMPTS)
        assert dist0 == dist1 == 0.0
        assert np.array_equal(out, TWO_K4)


# -----------------------------------------------------------------------
# tol (d = 1.5, 2.1, 2.5)
# -----------------------------------------------------------------------

def initial_distance(edges, d, seed, mixing_coeff):
    """D of the initial graph of the rewiring for the given seed and mixing_coeff."""
    _, info = dk_series.randomize(edges, d=d, seed=seed, mixing_coeff=mixing_coeff,
                                  rewiring_coeff=0, return_info=True)
    return info["initial_distance"]


class TestTolerance:
    @pytest.mark.parametrize("d", REWIRING_D)
    @pytest.mark.parametrize("method", ["greedy", "annealing"])
    def test_band_from_start(self, karate, d, method):
        """Check that tol at the initial D gives mixing_coeff x M attempts in the band and 'tolerance' (R larger)."""
        edges, _ = karate
        M = len(edges)
        tol = initial_distance(edges, d, 3, 10)
        _, info = dk_series.randomize(edges, d=d, seed=3, mixing_coeff=10, rewiring_coeff=20,
                                      tol=tol, method=method, return_info=True)
        assert info["initial_distance"] == tol
        assert info["stop_reason"] == "tolerance"
        assert info["n_attempts"] == 10 * M
        assert info["final_distance"] <= tol

    @pytest.mark.parametrize("d", REWIRING_D)
    @pytest.mark.parametrize("method", ["greedy", "annealing"])
    def test_band_cut_by_R(self, karate, d, method):
        """Check that the stop reason is 'max_attempts' when R runs out inside the band."""
        edges, _ = karate
        M = len(edges)
        tol = initial_distance(edges, d, 3, 10)
        _, info = dk_series.randomize(edges, d=d, seed=3, mixing_coeff=10, rewiring_coeff=5,
                                      tol=tol, method=method, return_info=True)
        assert info["stop_reason"] == "max_attempts"
        assert info["n_attempts"] == 5 * M
        assert info["final_distance"] <= tol

    @pytest.mark.parametrize("d", REWIRING_D)
    def test_strict_stops_at_start(self, karate, d):
        """Check that 'strict' with tol equal to the initial D makes no attempt and returns the initial graph."""
        edges, _ = karate
        tol = initial_distance(edges, d, 3, 10)
        start = dk_series.randomize(edges, d=START_D[d], seed=3, mixing_coeff=10)
        out, info = dk_series.randomize(edges, d=d, seed=3, mixing_coeff=10, tol=tol,
                                        method="strict", return_info=True)
        assert info["stop_reason"] == "tolerance"
        assert info["n_attempts"] == 0 and info["n_accepted"] == 0
        assert info["final_distance"] == info["initial_distance"] == tol
        assert np.array_equal(out, start)

    @pytest.mark.parametrize("d", [2.1, 2.5])
    @pytest.mark.parametrize("method", ["greedy", "strict", "annealing"])
    def test_tol_zero_on_two_k4(self, d, method):
        """Check that tol=0 on two disjoint K4 (d=2.1 and d=2.5) stops with 'tolerance' at a final D of
        exactly 0.0."""
        for seed in range(5):
            _, info = dk_series.randomize(TWO_K4, d=d, seed=seed, tol=0, method=method,
                                          return_info=True)
            assert info["stop_reason"] == "tolerance"
            assert info["final_distance"] == 0.0

    @pytest.mark.parametrize("d", REWIRING_D)
    @pytest.mark.parametrize("method", ["greedy", "strict", "annealing"])
    def test_unreached_tol(self, karate, d, method):
        """Check that a tol that is not reached gives 'max_attempts' after R attempts."""
        edges, _ = karate
        _, info = dk_series.randomize(edges, d=d, seed=0, tol=0, rewiring_coeff=1, method=method,
                                      return_info=True)
        assert info["stop_reason"] == "max_attempts"
        assert info["n_attempts"] == len(edges)
        assert info["final_distance"] > 0

    @pytest.mark.parametrize("d", REWIRING_D)
    def test_mixing_coeff_zero_stops_at_band(self, karate, d):
        """Check that with mixing_coeff=0, greedy stops as soon as D <= tol."""
        edges, _ = karate
        d0 = initial_distance(edges, d, 3, 0)
        _, info = dk_series.randomize(edges, d=d, seed=3, mixing_coeff=0, tol=d0,
                                      return_info=True)
        assert info["stop_reason"] == "tolerance" and info["n_attempts"] == 0
        _, info = dk_series.randomize(edges, d=d, seed=3, mixing_coeff=0, tol=d0 / 2,
                                      return_info=True)
        assert info["stop_reason"] == "tolerance"
        assert 0 < info["n_attempts"] < 500 * len(edges)
        assert info["final_distance"] <= d0 / 2

    @pytest.mark.parametrize("d", REWIRING_D)
    def test_triangle_free_band(self, d):
        """Check that for an input without triangles the band is reached when no triangle is left."""
        for seed in range(5):
            _, info = dk_series.randomize(K33, d=d, seed=seed, tol=0.5, return_info=True)
            assert info["stop_reason"] == "tolerance"
            assert info["final_distance"] == 0.0

    # The tests below call the rewiring kernels directly, with karate as the target.

    @pytest.mark.parametrize("kernel,d_start", KERNEL_START)
    @pytest.mark.parametrize("method", [_numba_core.METHOD_GREEDY, _numba_core.METHOD_ANNEALING])
    def test_band_entered_during_the_run(self, kernel, d_start, method):
        """Check that a band entered after some attempts adds exactly n_mix attempts; the attempt that
        enters it is not counted."""
        edges = kernel_karate()
        N, deg, k_size, coeff, tri = kernel_inputs_for(kernel, edges)
        start = kernel_start(d_start)
        loop = getattr(_numba_core, kernel)
        # With R = 0, the kernel returns the distance of the starting graph.
        _, dist0, _, norm, _, _, _ = loop(N, start, deg, tri, coeff, k_size, 1, 0, 0, method,
                                          -1.0, BIG)
        tol = dist0 / norm / 2
        # n_mix does not change the run before the band is entered.
        r0 = loop(N, start, deg, tri, coeff, k_size, 1, 50000, 0, method, tol, BIG)
        r37 = loop(N, start, deg, tri, coeff, k_size, 1, 50000, 37, method, tol, BIG)
        assert r0[6] == r37[6] == _numba_core.STATUS_TOLERANCE
        assert r0[4] > 0
        assert r37[4] == r0[4] + 37
        assert r0[2] / norm <= tol and r37[2] / norm <= tol

    @pytest.mark.parametrize("kernel,jdm,d_start", [("rewiring_loop_d15", 0, 1),
                                                    ("rewiring_loop_d21", 1, 2),
                                                    ("rewiring_loop_d25", 1, 2)])
    @pytest.mark.parametrize("method", [_numba_core.METHOD_GREEDY, _numba_core.METHOD_ANNEALING])
    def test_band_accepts_every_swap_inside_it(self, kernel, jdm, d_start, method):
        """Check that inside a band that holds every graph the rewiring accepts every swap that keeps the
        graph simple, as mixing_loop does."""
        edges = kernel_karate()
        N, deg, k_size, coeff, tri = kernel_inputs_for(kernel, edges)
        start = kernel_start(d_start)
        # tol = 1e9 holds every graph, so the run starts inside the band; it then draws the
        # same random numbers as mixing_loop with the same seed.
        r = getattr(_numba_core, kernel)(N, start, deg, tri, coeff, k_size, 9, 3000, 3000,
                                         method, 1e9, BIG)
        m = _numba_core.mixing_loop(N, start, deg, 9, 3000, jdm, BIG)
        assert (r[4], r[6]) == (3000, _numba_core.STATUS_TOLERANCE)
        assert np.array_equal(r[0], m[0]) and r[5] == m[2]


# -----------------------------------------------------------------------
# d = 2.1: joint degree matrix and average clustering coefficient
# -----------------------------------------------------------------------

def crafted_target(tri, differences):
    """A copy of the triangle counts tri with differences[k] added to tri[k]."""
    target = np.array(tri, dtype=np.int64)
    for k, diff in differences.items():
        target[k] += diff
    assert target.min() >= 0
    return target


class TestD21:
    @pytest.mark.parametrize("network_name", NETWORKS)
    def test_distances_equal_compare(self, network_name):
        """Check that the initial and final D of d=2.1 equal compare()['avg_cc_l1'] exactly, for the starting
        graph (the d=2 output for the same seed) and for the output."""
        edges, _ = load_network(network_name)
        start, _ = rand_cached(network_name, 2)
        out, info = rand_cached(network_name, 2.1)
        assert info["initial_distance"] == dk_series.compare(edges, start, verbose=False)["avg_cc_l1"]
        assert info["final_distance"] == dk_series.compare(edges, out, verbose=False)["avg_cc_l1"]

    @pytest.mark.parametrize("network_name", NETWORKS)
    def test_distance_is_relative_difference_of_average_clustering(self, network_name):
        """Check that D of d=2.1 is |c_avg' - c_avg| / c_avg with c_avg from networkx.average_clustering, for
        the starting graph, a graph rewired by 'strict' until D <= D_initial / 2, and the output."""
        nx = pytest.importorskip("networkx")
        edges, node_map = load_network(network_name)
        N = len(node_map)
        c_in = nx.average_clustering(dk_series.to_networkx(edges, N=N))

        def nx_distance(graph):
            return abs(nx.average_clustering(dk_series.to_networkx(graph, N=N)) - c_in) / c_in

        start, _ = rand_cached(network_name, 2)
        out, info = rand_cached(network_name, 2.1)
        tol = info["initial_distance"] / 2
        half, info_half = rand_cached(network_name, 2.1, method="strict", tol=tol)
        assert info_half["stop_reason"] == "tolerance" and info_half["final_distance"] <= tol
        # The starting graphs have D >= 0.04 (seed 0); the observed relative errors are below 1e-14.
        assert info["initial_distance"] == pytest.approx(nx_distance(start), rel=1e-12)
        # D is the difference c_avg' - c_avg divided by c_avg. When D is small, the difference loses
        # relative precision in both computations, so the error is bounded relative to c_avg
        # (absolute error of D) instead of relative to D; the observed errors are below 1e-15.
        for graph, distance in [(start, info["initial_distance"]), (half, info_half["final_distance"]),
                                (out, info["final_distance"])]:
            assert abs(distance - nx_distance(graph)) <= 1e-12

    @pytest.mark.parametrize("R", [0, 10, 300, 3000])
    def test_kernel_distance_is_absolute_value_of_signed_sum(self, R):
        """Check that rewiring_loop_d21 returns dist = |sum_k w_k (T*_k - T_k)| and norm = sum_k w_k T*_k
        bitwise, with w_k = 2 / (k (k - 1)) and the sums in increasing k, for the starting graph and the
        output (karate as the target)."""
        edges = kernel_karate()
        N, deg, k_size, coeff, tri = kernel_inputs(edges, avg_cc=True)
        for k in range(2, k_size):
            assert coeff[k] in (0.0, 2.0 / (k * (k - 1)))
        start = kernel_start(2)
        out, dist0, dist1, norm, n_att, _, _ = _numba_core.rewiring_loop_d21(
            N, start, deg, tri, coeff, k_size, 4, R, 0, _numba_core.METHOD_GREEDY, -1.0, BIG)
        assert n_att == R
        tri_start = _numba_core.triangles_per_class(N, start, deg, k_size)
        tri_out = _numba_core.triangles_per_class(N, out, deg, k_size)
        assert dist0 == avg_cc_dist(tri, tri_start, coeff)
        assert dist1 == avg_cc_dist(tri, tri_out, coeff)
        expected_norm = 0.0
        for k in range(2, k_size):
            expected_norm += coeff[k] * int(tri[k])
        assert norm == expected_norm
        if R >= 300:
            # The output has classes above and below the target, so the signed sum is much
            # smaller than the sum of the absolute values of its terms.
            abs_sum = sum(coeff[k] * abs(int(tri[k]) - int(tri_out[k])) for k in range(2, k_size))
            assert dist1 < abs_sum / 10

    def test_strict_stops_at_start_when_dist_is_zero(self):
        """Check that 'strict' of d=2.1 makes no attempt when dist evaluates to 0.0 while the triangle counts
        differ from the (crafted) target, whereas the per-class distance of d=2.5 does not stop there."""
        # w_2 * 1 + w_3 * (-3) = 1.0 + (1/3) * (-3) evaluates to exactly 0.0
        assert 0.0 + (2.0 / (2 * 1)) * 1 + (2.0 / (3 * 2)) * (-3) == 0.0
        start = kernel_start(2)
        N, deg, k_size, coeff, tri_start = kernel_inputs(start, avg_cc=True)
        _, _, _, coeff_ck, _ = kernel_inputs(start)
        target = crafted_target(tri_start, {2: 1, 3: -3})
        assert avg_cc_dist(target, tri_start, coeff) == 0.0
        out, dist0, dist1, _, n_att, n_acc, status = _numba_core.rewiring_loop_d21(
            N, start, deg, target, coeff, k_size, 0, 1000, 0, _numba_core.METHOD_STRICT, -1.0, BIG)
        assert (n_att, n_acc, status) == (0, 0, _numba_core.STATUS_TOLERANCE)
        assert dist0 == dist1 == 0.0
        assert np.array_equal(out, start)
        r = _numba_core.rewiring_loop_d25(N, start, deg, target, coeff_ck, k_size, 0, 1000, 0,
                                          _numba_core.METHOD_STRICT, -1.0, BIG)
        assert r[1] > 0.0
        assert (r[4], r[6]) == (1000, _numba_core.STATUS_MAX_ATTEMPTS)

    def test_strict_stops_when_a_swap_makes_dist_zero(self):
        """Check that 'strict' of d=2.1 stops as soon as an accepted swap makes dist evaluate to 0.0 while the
        triangle counts differ from the (crafted) target."""
        start = kernel_start(2)
        N, deg, k_size, coeff, tri_start = kernel_inputs(start, avg_cc=True)
        # mixing_loop and rewiring_loop draw the same pairs from the same seed. Find a seed whose
        # first attempt applies a swap that changes the average clustering coefficient.
        for seed in range(20):
            after, _, n_acc, _ = _numba_core.mixing_loop(N, start, deg, seed, 1, 1, BIG)
            tri_after = _numba_core.triangles_per_class(N, after, deg, k_size)
            if n_acc == 1 and avg_cc_dist(tri_after, tri_start, coeff) > 0.0:
                break
        else:
            pytest.fail("no seed in 0..19 gives a first swap that changes the average clustering")
        # The graph after this swap has dist = 0.0 for the target, and the starting graph has not.
        target = crafted_target(tri_after, {2: 1, 3: -3})
        assert avg_cc_dist(target, tri_after, coeff) == 0.0
        assert avg_cc_dist(target, tri_start, coeff) > 0.0
        out, dist0, dist1, _, n_att, n_acc, status = _numba_core.rewiring_loop_d21(
            N, start, deg, target, coeff, k_size, seed, 1000, 0, _numba_core.METHOD_STRICT, -1.0, BIG)
        assert (n_att, n_acc, status) == (1, 1, _numba_core.STATUS_TOLERANCE)
        assert dist0 > 0.0 and dist1 == 0.0
        assert np.array_equal(out, after)
        assert not np.array_equal(_numba_core.triangles_per_class(N, out, deg, k_size), target)

    def test_rounding_when_average_clustering_matches_exactly(self):
        """Check a starting graph whose c_avg equals the (crafted) target in exact arithmetic but whose dist is a
        rounding error: 'strict' does not stop at the start without tol (-1.0 in the kernel) or with tol=0,
        and stops there with tol=1e-12."""
        # w_2 * 1 + w_3 * (-2) + w_4 * (-2) = 1 - 2/3 - 1/3 = 0, but the floating-point sum is not 0.0
        assert Fraction(1) - 2 * Fraction(1, 3) - 2 * Fraction(1, 6) == 0
        start = kernel_start(2)
        N, deg, k_size, coeff, tri_start = kernel_inputs(start, avg_cc=True)
        target = crafted_target(tri_start, {2: 1, 3: -2, 4: -2})
        dist = avg_cc_dist(target, tri_start, coeff)
        assert 0.0 < dist < 1e-15
        for tol, stops in [(-1.0, False), (0.0, False), (1e-12, True)]:
            r = _numba_core.rewiring_loop_d21(N, start, deg, target, coeff, k_size, 0, 100, 0,
                                              _numba_core.METHOD_STRICT, tol, BIG)
            assert r[1] == dist
            if stops:
                assert (r[4], r[6]) == (0, _numba_core.STATUS_TOLERANCE)
            else:
                assert r[4] > 0

    def test_annealing_temperature_uses_average_clustering(self):
        """Check that 'annealing' of d=2.1 depends on the target only through its average clustering
        coefficient, the initial temperature included: started at karate, a (crafted) target with T*_2 - 10
        and T*_3 + 30 (w_2 * 10 = w_3 * 30, so c_avg is the same) accepts as many swaps as karate itself."""
        edges = kernel_karate()
        N, deg, k_size, coeff, tri = kernel_inputs(edges, avg_cc=True)
        target = crafted_target(tri, {2: -10, 3: 30})
        assert avg_cc_dist(target, tri, coeff) == 0.0
        for seed in range(5):
            plain, crafted = [
                _numba_core.rewiring_loop_d21(N, edges, deg, t, coeff, k_size, seed, 2000, 0,
                                              _numba_core.METHOD_ANNEALING, -1.0, BIG)
                for t in (tri, target)]
            # Both targets give each graph the same dist (up to rounding), hence the same temperature
            # (T0 = 1.64-1.72 for seeds 0-9) and acceptance rule (observed: the same output for seeds
            # 0-9). A temperature estimated from the per-class distance sum_k w_k |T*_k - T_k| (20 at
            # the start with the crafted target) is about 17 times higher (T0 = 28.9) and accepts
            # about twice as many swaps (2.0-2.4 times for seeds 0-9).
            assert crafted[5] <= 1.25 * plain[5]

    @pytest.mark.parametrize("mixing_coeff", [100, 0])
    def test_same_starting_graph_as_d25(self, karate, mixing_coeff):
        """Check that with the same seed and mixing_coeff, d=2.1 and d=2.5 start the rewiring from the same
        graph (returned by rewiring_coeff=0; both samples of num=2 are compared), that for the first sample
        this graph is the output of d=2, and that the initial D of d=2.1 and d=2.5 are those of this graph
        also when they rewire it."""
        edges, _ = karate
        for seed in range(3):
            out21, info21 = dk_series.randomize(edges, d=2.1, seed=seed, num=2, rewiring_coeff=0,
                                                mixing_coeff=mixing_coeff, return_info=True)
            out25, info25 = dk_series.randomize(edges, d=2.5, seed=seed, num=2, rewiring_coeff=0,
                                                mixing_coeff=mixing_coeff, return_info=True)
            for a, b, i21, i25 in zip(out21, out25, info21, info25):
                assert np.array_equal(a, b)
                result = dk_series.compare(edges, a, verbose=False)
                assert i21["initial_distance"] == i21["final_distance"] == result["avg_cc_l1"]
                assert i25["initial_distance"] == i25["final_distance"] == result["ddcc_l1"]
            start = dk_series.randomize(edges, d=2, seed=seed, mixing_coeff=mixing_coeff)
            assert np.array_equal(out21[0], start)
            result = dk_series.compare(edges, start, verbose=False)
            out, info = dk_series.randomize(edges, d=2.1, seed=seed, rewiring_coeff=5,
                                            mixing_coeff=mixing_coeff, return_info=True)
            assert info["initial_distance"] == result["avg_cc_l1"]
            assert info["n_accepted"] > 0 and not np.array_equal(out, start)
            _, info = dk_series.randomize(edges, d=2.5, seed=seed, rewiring_coeff=5,
                                          mixing_coeff=mixing_coeff, return_info=True)
            assert info["initial_distance"] == result["ddcc_l1"]


# -----------------------------------------------------------------------
# Output frequencies on small graphs (uniformity)
# -----------------------------------------------------------------------

# Degrees (3, 2, 2, 2, 2, 1); 36 simple graphs have these degrees
D1_UNIFORM_EXAMPLE = np.array([(0, 1), (0, 2), (0, 5), (1, 3), (2, 4), (3, 4)], dtype=np.int64)
# A triangle and a path of two edges; 28 simple graphs have these degrees and this JDM
D2_UNIFORM_EXAMPLE = np.array([(0, 4), (0, 5), (1, 2), (1, 3), (2, 3)], dtype=np.int64)


class TestUniformity:
    """Output frequencies on small graphs whose realizations can be listed.

    For n independent uniform samples on K graphs, the total variation (TV)
    distance between the frequencies and the uniform distribution is about
    0.4 * sqrt((K - 1) / n): 0.043 for K = 36 and 0.038 for K = 28 with
    n = 3000. Without the swaps, the exact samplers give TV = 0.267 (d = 1)
    and 0.399 (d = 2) on these examples (computed by enumerating their
    decision trees). The thresholds leave a wide margin, and every run uses
    a set seed.
    """

    @pytest.mark.parametrize("d,edges,K", [(1, D1_UNIFORM_EXAMPLE, 36), (2, D2_UNIFORM_EXAMPLE, 28)])
    def test_close_to_uniform(self, d, edges, K):
        """Check that the outputs of d=1 and d=2 are close to uniform over all realizations (TV < 0.1)."""
        omega = all_realizations(6, edges, same_jdm=(d == 2))
        assert len(omega) == K
        samples = dk_series.randomize(edges, d=d, seed=0, num=3000)
        assert tv_to_uniform(samples, omega) < 0.1

    @pytest.mark.parametrize("d,edges", [(1, D1_UNIFORM_EXAMPLE), (2, D2_UNIFORM_EXAMPLE)])
    def test_exact_sampler_alone_detected(self, d, edges):
        """Check that the measure detects the bias of the exact sampler alone (mixing_coeff=0, TV > 0.2)."""
        omega = all_realizations(6, edges, same_jdm=(d == 2))
        samples = dk_series.randomize(edges, d=d, seed=0, num=3000, mixing_coeff=0)
        assert tv_to_uniform(samples, omega) > 0.2


# -----------------------------------------------------------------------
# Printing
# -----------------------------------------------------------------------

class TestVerbose:
    @pytest.mark.parametrize("d,simple", D_SIMPLE)
    def test_randomize_silent_by_default(self, karate, capsys, d, simple):
        """Check that randomize() prints nothing by default and gives no UserWarning on karate."""
        edges, _ = karate
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dk_series.randomize(edges, d=d, seed=0, simple=simple, num=2, rewiring_coeff=5)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_read_network_silent_by_default(self, capsys):
        """Check that read_network() prints nothing by default and the counts with verbose=True."""
        path = os.path.join(DATA_DIR, NETWORK_FILES["karate"])
        dk_series.read_network(path)
        assert capsys.readouterr().out == ""
        dk_series.read_network(path, verbose=True)
        assert capsys.readouterr().out == "Network loaded: 34 nodes, 78 edges\n"

    @pytest.mark.parametrize("d,label", [(0, "0"), (1, "1"), (1.5, "1.5"), (2, "2"), (2.1, "2.1"),
                                         (2.5, "2.5"), (2.0, "2"), (np.int64(1), "1"),
                                         (np.float64(2.1), "2.1"), (np.float64(2.5), "2.5")])
    def test_verbose_header(self, karate, capsys, d, label):
        """Check the header line printed for each sample with verbose=True."""
        edges, _ = karate
        dk_series.randomize(edges, d=d, seed=0, num=2, rewiring_coeff=1, verbose=True)
        lines = capsys.readouterr().out.splitlines()
        headers = [line for line in lines if line.startswith("--- Randomization")]
        assert headers == [f"--- Randomization 1/2 (d={label}) ---",
                           f"--- Randomization 2/2 (d={label}) ---"]
        assert lines[0] == headers[0]

    @pytest.mark.parametrize("d,simple,n_lines", [(0, True, 1), (0, False, 1), (1, False, 1),
                                                  (2, False, 1), (1, True, 2), (2, True, 2),
                                                  (1.5, True, 4), (2.1, True, 4), (2.5, True, 4)])
    def test_verbose_line_count(self, karate, capsys, d, simple, n_lines):
        """Check the number of lines printed for one sample with verbose=True."""
        edges, _ = karate
        dk_series.randomize(edges, d=d, seed=0, simple=simple, rewiring_coeff=1, verbose=True)
        assert len(capsys.readouterr().out.splitlines()) == n_lines

    @pytest.mark.parametrize("d,label", [(1.5, "d=1.5"), (2.1, "d=2.1"), (2.5, "d=2.5")])
    def test_verbose_mixing_and_rewiring_lines(self, karate, capsys, d, label):
        """Check the mixing and rewiring lines printed with verbose=True."""
        edges, _ = karate
        M = len(edges)
        _, info = dk_series.randomize(edges, d=d, seed=0, rewiring_coeff=1, method="strict",
                                      verbose=True, return_info=True)
        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == f"--- Randomization 1/1 (d={label[2:]}) ---"
        assert re.fullmatch(rf"Mixing: {100 * M} swap attempts, \d+ accepted \(max_attempts\)", lines[1])
        assert lines[2] == f"Rewiring ({label}, method=strict): up to {M} attempts"
        assert lines[3] == (f"Rewiring stopped ({info['stop_reason']}) after {info['n_attempts']} "
                            f"attempts, {info['n_accepted']} accepted; D = {info['final_distance']:.6f} "
                            f"(initial {info['initial_distance']:.6f})")

    @pytest.mark.parametrize("d", [1, 2])
    def test_verbose_without_mixing_attempts(self, karate, capsys, d):
        """Check that the mixing line is printed also when floor(mixing_coeff x M) = 0."""
        edges, _ = karate
        dk_series.randomize(edges, d=d, seed=0, mixing_coeff=0, verbose=True)
        assert capsys.readouterr().out.splitlines() == [
            f"--- Randomization 1/1 (d={d}) ---",
            "Mixing: 0 swap attempts, 0 accepted (max_attempts)",
        ]

    @pytest.mark.parametrize("d,label", [(1.5, "d=1.5"), (2.1, "d=2.1"), (2.5, "d=2.5")])
    def test_verbose_without_attempts(self, karate, capsys, d, label):
        """Check that the mixing and rewiring lines are printed also with mixing_coeff=0 and rewiring_coeff=0."""
        edges, _ = karate
        _, info = dk_series.randomize(edges, d=d, seed=0, mixing_coeff=0, rewiring_coeff=0,
                                      verbose=True, return_info=True)
        D = info["initial_distance"]
        assert capsys.readouterr().out.splitlines() == [
            f"--- Randomization 1/1 (d={label[2:]}) ---",
            "Mixing: 0 swap attempts, 0 accepted (max_attempts)",
            f"Rewiring ({label}, method=annealing): up to 0 attempts",
            f"Rewiring stopped (max_attempts) after 0 attempts, 0 accepted; D = {D:.6f} "
            f"(initial {D:.6f})",
        ]


# -----------------------------------------------------------------------
# compare() and compare_multiple()
# -----------------------------------------------------------------------

PATH10 = np.array([(i, i + 1) for i in range(9)], dtype=np.int64)
# The paw graph (a triangle with a pendant edge) and the complete graph K4
PAW = np.array([(0, 1), (1, 2), (0, 2), (2, 3)], dtype=np.int64)
K4 = np.array([(a, b) for a in range(4) for b in range(a + 1, 4)], dtype=np.int64)


class TestCompare:
    def test_compare_returns_expected_keys(self):
        """Check the keys of the result of compare() and their order."""
        edges, _ = load_network("karate")
        rand, _ = rand_cached("karate", 2)
        result = dk_series.compare(edges, rand, verbose=False)
        assert list(result) == COMPARE_KEYS

    def test_compare_values_nonnegative(self):
        """Check that the distances are non-negative."""
        edges, _ = load_network("karate")
        rand, _ = rand_cached("karate", 2)
        result = dk_series.compare(edges, rand, verbose=False)
        for v in result.values():
            assert v >= 0

    def test_compare_self_is_zero(self, karate):
        """Check that a network compared with itself gives 0 for every distance."""
        edges, _ = karate
        result = dk_series.compare(edges, edges, verbose=False)
        assert result["degree_dist_l1"] == pytest.approx(0.0, abs=1e-9)
        assert result["jdm_l1"] == pytest.approx(0.0, abs=1e-9)
        assert result["ddcc_l1"] == pytest.approx(0.0, abs=1e-9)
        assert result["avg_cc_l1"] == 0.0

    def test_compare_multiple_returns_summary_and_list(self, karate):
        """Check the structure of the result of compare_multiple()."""
        edges, _ = karate
        rand_list = dk_series.randomize(edges, d=2, seed=0, num=5)
        summary, results = dk_series.compare_multiple(edges, rand_list, verbose=False)
        assert len(results) == 5
        assert list(summary) == COMPARE_KEYS
        for key in COMPARE_KEYS:
            assert set(summary[key]) == {"mean", "std"}

    def test_compare_multiple_mean_zero_d2(self, karate):
        """Check that d=2 outputs have zero mean degree and JDM distances."""
        edges, _ = karate
        rand_list = dk_series.randomize(edges, d=2, seed=0, num=5)
        summary, _ = dk_series.compare_multiple(edges, rand_list, verbose=False)
        assert summary["degree_dist_l1"]["mean"] == pytest.approx(0.0, abs=1e-9)
        assert summary["jdm_l1"]["mean"] == pytest.approx(0.0, abs=1e-9)

    def test_compare_multiple_single_array(self):
        """Check that compare_multiple() treats one edge array as one sample."""
        edges, _ = load_network("karate")
        rand, _ = rand_cached("karate", 2)
        summary, results = dk_series.compare_multiple(edges, rand, verbose=False)
        assert len(results) == 1
        expected = dk_series.compare(edges, rand, verbose=False)
        for key, value in expected.items():
            assert summary[key]["mean"] == value
            assert summary[key]["std"] == 0.0

    def test_compare_multiple_population_std(self):
        """Check that compare_multiple() reports the population standard deviation (ddof=0)."""
        path = np.array([(0, 1), (1, 2), (2, 3)], dtype=np.int64)
        star = np.array([(0, 1), (0, 2), (0, 3)], dtype=np.int64)
        summary, results = dk_series.compare_multiple(path, [path, star], verbose=False)
        # degree distributions (P(1), P(2), P(3)): path (0.5, 0.5, 0), star (0.75, 0, 0.25)
        assert [r["degree_dist_l1"] for r in results] == [0.0, 1.0]
        assert summary["degree_dist_l1"]["mean"] == 0.5
        assert summary["degree_dist_l1"]["std"] == 0.5

    def test_compare_multiple_empty(self, karate):
        """Check that compare_multiple() raises ValueError for an empty list."""
        edges, _ = karate
        with pytest.raises(ValueError, match=re.escape("rand_edges_list must contain at least one edge array")):
            dk_series.compare_multiple(edges, [], verbose=False)

    def test_compare_accepts_lists(self):
        """Check that compare() accepts edge lists and gives the same result as for arrays."""
        edges, _ = load_network("karate")
        rand, _ = rand_cached("karate", 2.5)
        expected = dk_series.compare(edges, rand, verbose=False)
        assert dk_series.compare(edges.tolist(), rand.tolist(), verbose=False) == expected

    @pytest.mark.parametrize("bad,error,msg", [
        (np.array([[0.0, 1.0]]), TypeError, "rand_edges must contain integer node indices; got dtype float64"),
        (np.empty((0, 2), dtype=np.int64), ValueError, "rand_edges must contain at least one edge"),
        (np.array([0, 1, 2]), ValueError, "rand_edges must be an array of shape (M, 2); got an array of shape (3,)"),
        (np.array([[0, -1]]), ValueError, "rand_edges must contain non-negative node indices; got -1"),
    ])
    def test_compare_rejects_invalid_edges(self, bad, error, msg):
        """Check the errors of compare() for edge arrays of the wrong dtype or shape, empty or negative."""
        with pytest.raises(error, match=re.escape(msg)):
            dk_series.compare(PATH10, bad, verbose=False)

    @pytest.mark.parametrize("network_name", ["karate", "dolphins", "netscience"])
    @pytest.mark.parametrize("d,simple", [(0, True), (1, True), (1, False), (2, False), (2.1, True),
                                          (2.5, True)])
    def test_compare_ddcc_matches_node_averages(self, network_name, d, simple):
        """Check that ddcc_l1 agrees with c(k) computed as the average local clustering per degree
        (multigraph outputs of simple=False included)."""
        edges, _ = load_network(network_name)
        rand, _ = rand_cached(network_name, d, simple)
        N = int(max(edges.max(), rand.max())) + 1
        deg_o = _core._compute_degrees(N, edges)
        deg_r = _core._compute_degrees(N, rand)
        max_k = int(max(deg_o.max(), deg_r.max()))
        c_o, _ = _core._compute_ddcc(N, edges, deg_o, max_k)
        c_r, _ = _core._compute_ddcc(N, rand, deg_r, max_k)
        expected = float(np.sum(np.abs(c_r - c_o)) / np.sum(c_o))
        ddcc = dk_series.compare(edges, rand, verbose=False)["ddcc_l1"]
        assert ddcc == pytest.approx(expected, rel=1e-12, abs=1e-15)

    @pytest.mark.parametrize("network_name", ["karate", "dolphins", "netscience"])
    @pytest.mark.parametrize("d,simple", [(0, True), (1, True), (1, False), (2, False), (2.1, True),
                                          (2.5, True)])
    def test_compare_avg_cc_matches_node_averages(self, network_name, d, simple):
        """Check that avg_cc_l1 agrees with |c_avg' - c_avg| / c_avg, with c_avg the average of the local
        clustering over all nodes (multigraph outputs of simple=False included)."""
        edges, _ = load_network(network_name)
        rand, _ = rand_cached(network_name, d, simple)
        N = int(max(edges.max(), rand.max())) + 1
        deg_o = _core._compute_degrees(N, edges)
        deg_r = _core._compute_degrees(N, rand)
        max_k = int(max(deg_o.max(), deg_r.max()))
        c_o, N_k_o = _core._compute_ddcc(N, edges, deg_o, max_k)
        c_r, N_k_r = _core._compute_ddcc(N, rand, deg_r, max_k)
        c_avg_o = float(np.sum(N_k_o * c_o)) / N
        c_avg_r = float(np.sum(N_k_r * c_r)) / N
        expected = abs(c_avg_r - c_avg_o) / c_avg_o
        avg_cc = dk_series.compare(edges, rand, verbose=False)["avg_cc_l1"]
        # avg_cc_l1 is a difference of two averages divided by c_avg; the outputs of d=2.1 and
        # d=2.5 make it small, so the error is bounded relative to c_avg (observed: below 1e-15).
        assert abs(avg_cc - expected) <= 1e-12
        if expected > 0.1:
            assert avg_cc == pytest.approx(expected, rel=1e-12)

    def test_compare_avg_cc_example(self):
        """Check avg_cc_l1 on a small example: the paw graph has c_avg = (1 + 1 + 1/3 + 0) / 4 = 7/12 and K4
        has c_avg = 1, so avg_cc_l1 = (5/12) / (7/12) = 5/7 (and 1 in the other direction)."""
        assert dk_series.compare(PAW, K4, verbose=False)["avg_cc_l1"] == pytest.approx(5 / 7, rel=1e-15)
        assert dk_series.compare(K4, PAW, verbose=False)["avg_cc_l1"] == pytest.approx(5 / 12, rel=1e-15)
        assert dk_series.compare(PAW, PAW, verbose=False)["avg_cc_l1"] == 0.0

    def test_compare_avg_cc_zero_for_same_average_clustering(self):
        """Check that avg_cc_l1 is 0.0, while ddcc_l1 is not, for two graphs with the same c_avg but different
        c(k): the bowtie (two triangles that share a node) and K4 with a fifth node joined to two of its
        nodes both have c_avg = 13/15."""
        bowtie = np.array([(0, 1), (0, 4), (1, 4), (2, 3), (2, 4), (3, 4)], dtype=np.int64)
        k4_plus = np.array([(0, 1), (0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)], dtype=np.int64)
        result = dk_series.compare(bowtie, k4_plus, verbose=False)
        assert result["avg_cc_l1"] == 0.0
        assert result["ddcc_l1"] > 0.0

    def test_compare_avg_cc_keeps_a_rounding_error(self):
        """Check that avg_cc_l1 is not rounded to 0.0 when c_avg is the same in exact arithmetic but the terms
        cancel only up to rounding (T_k - T'_k = -1, 2, 2 for k = 2, 3, 4), and that it equals D of the d=2.1
        rewiring for this pair (the two graphs have the same joint degree matrix)."""
        orig = np.array([(0, 1), (0, 3), (0, 5), (0, 7), (1, 2), (1, 4), (1, 8), (2, 3), (3, 4), (3, 7),
                         (4, 6), (4, 8), (5, 6), (5, 8), (6, 7)], dtype=np.int64)
        rand = np.array([(0, 1), (0, 2), (0, 4), (0, 7), (1, 3), (1, 5), (1, 6), (2, 4), (3, 4), (3, 7),
                         (3, 8), (4, 6), (5, 7), (5, 8), (6, 8)], dtype=np.int64)
        N, deg, k_size, coeff, tri_orig = kernel_inputs(orig, avg_cc=True)
        tri_rand = _numba_core.triangles_per_class(N, rand, deg, k_size)
        assert jdm_counts(rand, N) == jdm_counts(orig, N)
        assert [int(tri_orig[k]) - int(tri_rand[k]) for k in range(2, k_size)] == [-1, 2, 2]
        assert sum(Fraction(2, k * (k - 1)) * (int(tri_orig[k]) - int(tri_rand[k])) for k in range(2, k_size)) == 0
        avg_cc = dk_series.compare(orig, rand, verbose=False)["avg_cc_l1"]
        assert 0.0 < avg_cc < 1e-15
        _, dist0, _, norm, _, _, _ = _numba_core.rewiring_loop_d21(
            N, rand, deg, tri_orig, coeff, k_size, 0, 0, 0, _numba_core.METHOD_GREEDY, -1.0, BIG)
        assert avg_cc == dist0 / norm

    def test_compare_verbose_table(self, capsys):
        """Check the tables printed by compare() and compare_multiple() with verbose=True: one line per
        distance, in the order of the keys, with the values aligned."""
        dk_series.compare(PAW, K4)
        assert capsys.readouterr().out.splitlines() == [
            "=" * 50,
            "  Comparison results",
            "=" * 50,
            "  Degree dist.  P(k)   L1 : 1.500000",
            "  Joint deg.    P(k,l) L1 : 2.000000",
            "  DDCC          c(k)   L1 : 1.250000  (normalized)",
            "  Avg. clust.   c_avg  L1 : 0.714286  (normalized)",
            "=" * 50,
        ]
        dk_series.compare_multiple(PAW, [K4, PAW])
        assert capsys.readouterr().out.splitlines() == [
            "=" * 55,
            "  Comparison results (mean \u00b1 std over 2 samples)",
            "=" * 55,
            "  Degree dist.  P(k)   L1 : 0.750000 \u00b1 0.750000",
            "  Joint deg.    P(k,l) L1 : 1.000000 \u00b1 1.000000",
            "  DDCC          c(k)   L1 : 0.625000 \u00b1 0.625000  (normalized)",
            "  Avg. clust.   c_avg  L1 : 0.357143 \u00b1 0.357143  (normalized)",
            "=" * 55,
        ]

    def test_compare_ddcc_zero_for_same_triangle_counts(self):
        """Check that ddcc_l1 is exactly 0.0 when every degree class has the same number of triangles."""
        out, info = dk_series.randomize(TWO_K4, d=2.5, seed=0, return_info=True)
        assert info["final_distance"] == 0.0
        assert dk_series.compare(TWO_K4, out, verbose=False)["ddcc_l1"] == 0.0

    def test_compare_triangle_free(self):
        """Check that ddcc_l1 and avg_cc_l1 are 0.0 between two networks without triangles."""
        star = np.array([(0, i) for i in range(1, 10)], dtype=np.int64)
        for rand in (PATH10, star):
            result = dk_series.compare(PATH10, rand, verbose=False)
            assert result["ddcc_l1"] == 0.0
            assert result["avg_cc_l1"] == 0.0

    def test_compare_triangles_only_in_randomized(self):
        """Check that ddcc_l1 and avg_cc_l1 are inf when only the randomized network has triangles, and the
        summary in that case."""
        path = np.array([(0, 1), (1, 2), (2, 3)], dtype=np.int64)
        result = dk_series.compare(path, PAW, verbose=False)
        assert result["ddcc_l1"] == math.inf
        assert result["avg_cc_l1"] == math.inf
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            summary, _ = dk_series.compare_multiple(path, [PAW, path], verbose=False)
        for key in ("ddcc_l1", "avg_cc_l1"):
            assert summary[key]["mean"] == math.inf
            assert math.isnan(summary[key]["std"])


# -----------------------------------------------------------------------
# Conversions
# -----------------------------------------------------------------------

class TestConversions:
    def test_to_networkx_node_count(self, karate):
        """Check that to_networkx() keeps every node of a randomized network."""
        pytest.importorskip("networkx")
        _, node_map = karate
        rand, _ = rand_cached("karate", 2)
        G = dk_series.to_networkx(rand, node_map)
        assert G.number_of_nodes() == len(node_map)

    def test_to_networkx_edge_count(self, karate):
        """Check that to_networkx() keeps every edge of a simple randomized network."""
        pytest.importorskip("networkx")
        _, node_map = karate
        rand, _ = rand_cached("karate", 2)
        G = dk_series.to_networkx(rand, node_map)
        assert G.number_of_edges() == len(rand)

    def test_to_networkx_uses_original_ids(self, karate):
        """Check that to_networkx() labels the nodes with the original IDs."""
        pytest.importorskip("networkx")
        _, node_map = karate
        rand, _ = rand_cached("karate", 2)
        G = dk_series.to_networkx(rand, node_map)
        assert set(G.nodes()) == set(node_map.tolist())

    def test_to_networkx_keeps_isolated_nodes(self):
        """Check that to_networkx() keeps nodes without edges."""
        pytest.importorskip("networkx")
        edges = np.array([(0, 1), (1, 2)], dtype=np.int64)
        G = dk_series.to_networkx(edges, np.array([10, 20, 30, 40]))
        assert set(G.nodes()) == {10, 20, 30, 40}
        assert G.number_of_edges() == 2
        assert set(dk_series.to_networkx(edges, N=5).nodes()) == {0, 1, 2, 3, 4}
        assert set(dk_series.to_networkx(edges).nodes()) == {0, 1, 2}

    def test_to_networkx_warns_on_merged_edges(self):
        """Check that to_networkx() warns when networkx.Graph merges repeated edges."""
        pytest.importorskip("networkx")
        edges = np.array([(0, 1), (1, 0), (1, 2), (1, 2)], dtype=np.int64)
        msg = ("2 duplicate edge(s) were merged into single edges by networkx.Graph; "
               "pass multigraph=True to keep them.")
        with pytest.warns(UserWarning, match=re.escape(msg)) as record:
            G = dk_series.to_networkx(edges)
        assert G.number_of_edges() == 2
        # stacklevel=2: the warning points to the line that called to_networkx()
        assert [w.filename for w in record if str(w.message) == msg] == [__file__]

    def test_to_networkx_multigraph(self):
        """Check that multigraph=True keeps every row as an edge, without a warning."""
        nx = pytest.importorskip("networkx")
        edges = np.array([(0, 1), (1, 0), (1, 2), (1, 2), (2, 2)], dtype=np.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            G = dk_series.to_networkx(edges, multigraph=True)
        assert isinstance(G, nx.MultiGraph)
        assert G.number_of_edges() == len(edges)

    def test_to_networkx_multigraph_output(self):
        """Check that a simple=False output keeps its number of edges as a networkx.MultiGraph."""
        pytest.importorskip("networkx")
        _, node_map = load_network("karate")
        rand, _ = rand_cached("karate", 2, False)
        G = dk_series.to_networkx(rand, node_map, multigraph=True)
        assert G.number_of_edges() == len(rand)
        assert G.number_of_nodes() == len(node_map)

    def test_to_networkx_keeps_self_loops(self):
        """Check that networkx.Graph keeps a self-loop without a warning."""
        pytest.importorskip("networkx")
        edges = np.array([(0, 0), (0, 1)], dtype=np.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            G = dk_series.to_networkx(edges)
        assert G.number_of_edges() == 2

    def test_to_igraph_node_count(self, karate):
        """Check that to_igraph() has N vertices."""
        pytest.importorskip("igraph")
        _, node_map = karate
        N = len(node_map)
        rand, _ = rand_cached("karate", 2)
        g = dk_series.to_igraph(rand, N=N, node_map=node_map)
        assert g.vcount() == N

    def test_to_igraph_edge_count(self, karate):
        """Check that to_igraph() keeps every edge."""
        pytest.importorskip("igraph")
        _, node_map = karate
        N = len(node_map)
        rand, _ = rand_cached("karate", 2)
        g = dk_series.to_igraph(rand, N=N, node_map=node_map)
        assert g.ecount() == len(rand)

    def test_to_igraph_default_N(self):
        """Check the number of vertices of to_igraph() when N is omitted, and the vertex names."""
        pytest.importorskip("igraph")
        edges = np.array([(0, 1), (1, 2)], dtype=np.int64)
        assert dk_series.to_igraph(edges).vcount() == 3
        g = dk_series.to_igraph(edges, node_map=np.array([10, 20, 30, 40]))
        assert g.vcount() == 4
        assert g.vs["name"] == [10, 20, 30, 40]

    def test_to_igraph_rejects_node_map_as_N(self, karate):
        """Check that to_igraph() raises TypeError with a hint when node_map is passed in place of N."""
        pytest.importorskip("igraph")
        edges, node_map = karate
        msg = ("N must be an integer or None; got ndarray. To pass node_map, use "
               "to_igraph(edges, node_map=node_map).")
        with pytest.raises(TypeError, match=re.escape(msg)):
            dk_series.to_igraph(edges, node_map)

    def test_to_igraph_keeps_multi_edges(self):
        """Check that to_igraph() keeps multi-edges and self-loops."""
        pytest.importorskip("igraph")
        edges = np.array([(0, 1), (1, 0), (1, 2), (2, 2)], dtype=np.int64)
        g = dk_series.to_igraph(edges)
        assert g.ecount() == len(edges)
        assert g.vcount() == 3
