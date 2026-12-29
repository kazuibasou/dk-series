"""
dK-series randomization of networks.

The dK-series is a family of random graph models that preserve the
statistics of an input network up to a chosen d: the number of nodes and
edges (d = 0), the degree sequence (d = 1) and the joint degree matrix
(d = 2). d = 1.5 adds the degree-dependent clustering coefficient c(k) to
d = 1, and d = 2.5 adds it to d = 2; c(k) is targeted by rewiring.

Examples
--------
>>> import dk_series
>>> edges, node_map = dk_series.read_network("data/example-network.txt")
>>> rand_edges = dk_series.randomize(edges, d=2, seed=42)
>>> rand_edges, info = dk_series.randomize(edges, d=2.5, seed=42, return_info=True)
>>> G = dk_series.to_networkx(rand_edges, node_map)
>>> g = dk_series.to_igraph(rand_edges, node_map=node_map)
"""
__version__ = "2.0.0"

import warnings

import numpy as np

from ._io import read_network, write_network
from ._convert import to_networkx, to_igraph
from ._core import (
    randomize_d0, randomize_d1, randomize_d1_exact, randomize_d1_mixed, randomize_d15,
    randomize_d2, randomize_d2_exact, randomize_d2_mixed, randomize_d25,
    _compute_degrees, _empty_info, _count, _MAX_COUNT,
)
from ._validate import compare, compare_multiple


# Accepted values of d, and the strings used to display them
_D_STRINGS = {0.0: "0", 1.0: "1", 1.5: "1.5", 2.0: "2", 2.5: "2.5"}
_METHODS = ("greedy", "strict", "annealing")


def _is_real(x):
    """Return True if x is an int, float, np.integer or np.floating, and not a bool."""
    return (isinstance(x, (int, float, np.integer, np.floating))
            and not isinstance(x, (bool, np.bool_)))


def _is_nonnegative_finite(x):
    """Return True if the real number x is finite and non-negative."""
    if isinstance(x, (int, np.integer)):
        return bool(x >= 0)
    return bool(np.isfinite(x)) and bool(x >= 0)


def _is_float_convertible(x):
    """Return True if float(x) is finite (False for integers beyond the float range)."""
    try:
        return bool(np.isfinite(float(x)))
    except OverflowError:
        return False


def randomize(edges, d=2, seed=None, num=1, rewiring_coeff=500, simple=True, *,
              method="greedy", tol=None, mixing_coeff=100, return_info=False,
              verbose=False):
    """
    Generate random networks that preserve the dK-series statistics of a
    network up to d.

    Parameters
    ----------
    edges : array_like of int, shape (M, 2)
        Edge array of shape (M, 2) with node indices 0..N-1, e.g. as returned
        by read_network(). Each row is one edge. N is edges.max() + 1.
    d : int or float
        One of 0, 1, 1.5, 2, 2.5. Default 2.
    seed : None, int or numpy.random.Generator
        Seed passed to numpy.random.default_rng. The num samples are drawn
        one after another from a single generator, so with the same seed the
        result for num=1 equals the first sample for num > 1.
    num : int
        Number of randomized networks. With num=1 the function returns one
        edge array; with num > 1 it returns a list of edge arrays.
    rewiring_coeff : int or float
        For d = 1.5 and 2.5: the rewiring makes at most
        R = rewiring_coeff * M attempts. Default 500. It can stop earlier
        when tol is given or when method='strict' reaches D = 0.
    simple : bool
        Default True. If True, the output is a simple graph (no self-loops
        or multi-edges), and the input must also be a simple graph. If
        False, d = 0, 1 and 2 use faster configuration-model-type
        constructions, and the output may contain self-loops and
        multi-edges. d = 1.5 and 2.5 support only simple=True because the
        degree-dependent clustering coefficient c(k) is defined for simple
        graphs.
    method : {'greedy', 'strict', 'annealing'}
        For d = 1.5 and 2.5: acceptance rule of the rewiring. 'greedy'
        (default) accepts a swap if it does not increase D. 'strict' accepts
        a swap only if it decreases D, and stops when D reaches 0.
        'annealing' uses simulated annealing: the initial temperature is
        estimated from the data, the temperature is lowered geometrically
        over the first 90% of the attempts, the best state found is then
        restored, and the remaining 10% of the attempts use the 'greedy'
        rule. With a small rewiring_coeff, 'annealing' can end with a larger
        D than 'greedy', because it spends the first part of the attempts
        on exploration at high temperature.
    tol : float or None
        For d = 1.5 and 2.5. Default None (use all R attempts). With
        'greedy' or 'annealing', once D <= tol, the rewiring continues for
        mixing_coeff * M attempts, accepting only swaps that keep D <= tol,
        and then stops (at most R attempts in total). With 'strict', the
        rewiring stops as soon as D <= tol.
    mixing_coeff : int or float
        For simple=True with d = 1, 1.5, 2 and 2.5. Default 100. The graph
        drawn by the exact sampler for d = 1 (degrees) or d = 2 (joint
        degree matrix) is further randomized by mixing_coeff * M swap
        attempts that preserve the degrees (d = 1) or the joint degree
        matrix (d = 2) and keep the graph simple, which brings the output
        close to a uniform sample. For d = 2, graphs with many edges and a
        heavy-tailed degree distribution may need a larger value. For
        d = 1.5 and 2.5, this graph is the starting point of the rewiring,
        and mixing_coeff * M is also the number of attempts after D <= tol
        is reached (see tol). With 0, the sampler's output is used as is.
        For d = 1 and 2 it is not a uniform sample, and its log importance
        weight is returned in info['log_weight'] when return_info=True.
    return_info : bool
        Default False. If True, return (result, info), where info is a dict
        (a list of dicts if num > 1).
    verbose : bool
        Default False. If True, print progress messages.

    Returns
    -------
    result : ndarray of shape (M, 2), or list of ndarray
        With num=1, one int64 edge array of shape (M, 2); with num > 1, a
        list of num such arrays.
    info : dict, or list of dict
        Returned only if return_info=True: with num=1, a dict; with
        num > 1, a list of num dicts, one per sample. See Notes.

    Raises
    ------
    TypeError
        If num is not an integer; if tol, rewiring_coeff or mixing_coeff is
        not a real number (bool is not accepted; tol may also be None); or
        if edges does not contain integers.
    ValueError
        If d is not one of 0, 1, 1.5, 2, 2.5 (values of other types, such as
        bool or str, included); if num < 1; if method is not 'greedy',
        'strict' or 'annealing'; if tol, rewiring_coeff or mixing_coeff is
        negative, nan or inf; if edges does not have shape (M, 2), has no
        rows, contains a negative index or contains an index greater than
        2**63 - 1 (with an unsigned integer dtype); if rewiring_coeff * M or
        mixing_coeff * M exceeds the largest supported number of attempts
        (about 9.2e16); if d is 1.5 or 2.5 and simple=False; or if
        simple=True and edges contains self-loops or duplicate edges
        ('u v' and 'v u' count as the same edge).

    Warns
    -----
    UserWarning
        If no pair of edges can be swapped while preserving the degree
        sequence (d = 1 and 1.5) or the joint degree matrix (d = 2 and 2.5),
        as in a star or a triangle. No swap is then performed.
    UserWarning
        If pairs of edges that can be swapped are so rare that the number of
        pair draws reaches its cap, 100 times the planned number of
        attempts. The swaps then stop before the planned number of
        attempts.

    Notes
    -----
    The randomization for each d (simple=True unless stated otherwise):

    - d = 0: a uniformly random simple graph with N nodes and M edges. With
      simple=False, the two end nodes of each edge are drawn independently
      and uniformly from the N nodes.
    - d = 1: a simple graph with the degree sequence of the input, drawn by
      the sampler of Del Genio et al. (2010) and randomized further by
      mixing_coeff * M degree-preserving swap attempts. With simple=False,
      the configuration model.
    - d = 2: a simple graph with the joint degree matrix of the input, drawn
      by the sampler of Bassler et al. (2015) and randomized further by
      mixing_coeff * M swap attempts that preserve the joint degree matrix.
      With simple=False, stub matching that preserves the joint degree
      matrix.
    - d = 1.5 and 2.5: the output of d = 1 (for d = 1.5) or d = 2 (for
      d = 2.5) is rewired by swaps that preserve the degree sequence
      (d = 1.5) or the joint degree matrix (d = 2.5) and keep the graph
      simple, so that the degree-dependent clustering coefficient c(k)
      approaches that of the input. d = 1.5 does not constrain the joint
      degree matrix.

    The numbers of attempts rewiring_coeff * M and mixing_coeff * M are
    rounded down to integers. rewiring_coeff, method and tol are used only
    for d = 1.5 and 2.5, and mixing_coeff only for d = 1, 1.5, 2 and 2.5
    with simple=True. For the other d, and for simple=False, these
    arguments are checked and then ignored.

    D is the normalized L1 distance between the degree-dependent clustering
    coefficient c'(k) of a graph and the c(k) of the input,
    D = sum_k |c'(k) - c(k)| / sum_k c(k). For the output of d = 1.5 and
    2.5, D equals compare(edges, result)['ddcc_l1']. If the input has no
    triangles, D is 0 for a graph without triangles and inf for a graph
    with triangles.

    With tol and method='greedy' or 'annealing', the attempts after
    D <= tol is reached (the attempts inside the tolerance band D <= tol)
    accept only swaps that keep D <= tol. If tol is close to the smallest D
    that the rewiring reaches, few of these swaps are accepted, so the
    output can stay close to the first graph that reached D <= tol;
    increasing mixing_coeff together with rewiring_coeff (all attempts
    count toward R) gives more accepted swaps inside the band.

    For d = 1.5 and 2.5, the rewiring moves c(k) toward that of the input;
    the output is not guaranteed to be a uniform sample of the graphs with
    the preserved statistics.

    N = edges.max() + 1 is the number of nodes: for d = 0, indices that do
    not appear in edges are also nodes of the random graph, and for d >= 1,
    memory and time grow with N. The node indices should therefore be
    0..N-1 without gaps, as returned by read_network(). Other indices can
    be relabeled with
    nodes, inverse = np.unique(edges, return_inverse=True); then
    inverse.reshape(-1, 2) is the relabeled edge array, and nodes[i] is the
    original index of node i.

    info has six keys:

    - 'initial_distance' (float or None): D of the graph at which the
      rewiring starts (d = 1.5 and 2.5).
    - 'final_distance' (float or None): D of the output (d = 1.5 and 2.5).
    - 'stop_reason' (str or None): why the swaps stopped (see below).
    - 'n_attempts' (int or None): number of swap attempts.
    - 'n_accepted' (int or None): number of accepted swaps.
    - 'log_weight' (float or None): for d = 1 and 2 with
      floor(mixing_coeff * M) = 0, the log importance weight of the output
      of the exact sampler, which is then returned as it is.

    For d = 0, and for simple=False, all six values are None. For d = 1 and
    2, the distances are None, and stop_reason, n_attempts and n_accepted
    describe the mixing. For d = 1.5 and 2.5, they describe the rewiring,
    not the mixing that draws its starting graph, and log_weight is None.
    The proposals that estimate the initial temperature of 'annealing' are
    not counted in n_attempts.

    stop_reason takes one of three values:

    - 'max_attempts': all planned attempts were made (for d = 1.5 and 2.5:
      all R attempts were made, including when R ran out inside the
      tolerance band), or the swaps stopped at the cap on pair draws (a
      warning is issued).
    - 'tolerance': 'strict' reached D <= tol (D = 0 if tol is None), or
      'greedy' or 'annealing' reached D <= tol and then made
      mixing_coeff * M attempts inside the band.
    - 'no_rewirable_pair': no pair of edges can be swapped, so no attempt
      was made (a warning is issued).

    For d = 1.5 and 2.5, the mixing that draws the starting graph can also
    issue the warnings, while info describes the rewiring only; stop_reason
    then tells how the rewiring stopped.

    The num samples are drawn one after another from the generator
    numpy.random.default_rng(seed). The same seed gives the same results
    and info, and the result for num=1 equals the first sample for
    num > 1. A numpy.random.Generator passed as seed is used as it is, so
    its state advances.
    """
    # 1. d
    d_val = None
    if _is_real(d):
        for value in _D_STRINGS:
            if d == value:
                d_val = value
                break
    if d_val is None:
        raise ValueError(f"d must be one of 0, 1, 1.5, 2, 2.5; got {d!r}")

    # 2. num
    if isinstance(num, (bool, np.bool_)) or not isinstance(num, (int, np.integer)):
        raise TypeError(f"num must be an integer; got {num!r}")
    if num < 1:
        raise ValueError(f"num must be at least 1; got {num!r}")

    # 3. method
    if not (isinstance(method, str) and method in _METHODS):
        raise ValueError(
            f"method must be one of 'greedy', 'strict', 'annealing'; got {method!r}"
        )

    # 4. tol
    if tol is not None:
        msg = f"tol must be None or a non-negative finite number; got {tol!r}"
        if not _is_real(tol):
            raise TypeError(msg)
        if not (_is_nonnegative_finite(tol) and _is_float_convertible(tol)):
            raise ValueError(msg)

    # 5. rewiring_coeff and mixing_coeff
    for name, value in (("rewiring_coeff", rewiring_coeff), ("mixing_coeff", mixing_coeff)):
        msg = f"{name} must be a non-negative finite number; got {value!r}"
        if not _is_real(value):
            raise TypeError(msg)
        if not _is_nonnegative_finite(value):
            raise ValueError(msg)

    # 6. edges
    arr = np.asarray(edges)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"edges must be an array of shape (M, 2); got an array of shape {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError("edges must contain at least one edge")
    if arr.dtype.kind not in "iu":
        raise TypeError(
            f"edges must contain integer node indices; got dtype {arr.dtype}. "
            "If the values are integers, convert them with edges.astype(np.int64)."
        )
    if arr.min() < 0:
        raise ValueError(
            f"edges must contain non-negative node indices; got {int(arr.min())}"
        )
    if arr.dtype.kind == "u" and arr.max() > np.iinfo(np.int64).max:
        raise ValueError(
            f"edges must contain node indices at most {np.iinfo(np.int64).max}; "
            f"got {int(arr.max())}"
        )
    # A copy, so that the array of the caller is never modified
    edges_i = arr.astype(np.int64, copy=True)
    M = len(edges_i)
    for name, value in (("rewiring_coeff", rewiring_coeff), ("mixing_coeff", mixing_coeff)):
        if _count(value, M) > _MAX_COUNT:
            raise ValueError(
                f"{name} is too large for this graph: {name} * M must be at most "
                f"{_MAX_COUNT}; got {name}={value!r} with M={M}"
            )

    # 7. d and simple
    simple = bool(simple)
    if d_val in (1.5, 2.5) and not simple:
        raise ValueError(
            "d=1.5 and d=2.5 support only simple=True, because the degree-dependent "
            "clustering coefficient c(k) is defined for simple graphs."
        )

    # 8. simple=True requires a simple input graph
    if simple:
        loops = int(np.count_nonzero(edges_i[:, 0] == edges_i[:, 1]))
        others = edges_i[edges_i[:, 0] != edges_i[:, 1]]
        dups = len(others) - len(np.unique(np.sort(others, axis=1), axis=0))
        if loops > 0 or dups > 0:
            msg = (
                f"The input is not a simple graph: it contains {loops} self-loop(s) and "
                f"{dups} duplicate edge(s) (an edge listed more than once; 'u v' and "
                "'v u' count as the same edge). simple=True requires a simple graph as "
                "input. To remove them, use\n"
                "    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)"
            )
            if d_val in (0.0, 1.0, 2.0):
                msg += "\nTo treat the input as a multigraph instead, pass simple=False."
            raise ValueError(msg)

    # 9. Preparation
    N = int(edges_i.max()) + 1
    # d = 0 does not use the degrees, so it allocates no array of size N
    degrees = None if d_val == 0.0 else _compute_degrees(N, edges_i)
    rng = np.random.default_rng(seed)
    d_str = _D_STRINGS[d_val]

    results = []
    infos = []
    for i in range(num):
        if verbose:
            print(f"--- Randomization {i+1}/{num} (d={d_str}) ---")
        if d_val == 0.0:
            out = randomize_d0(N, M, rng, simple)
            info = _empty_info()
        elif d_val == 1.0:
            if simple:
                out, info = randomize_d1_mixed(N, edges_i, degrees, rng,
                                               mixing_coeff=mixing_coeff, verbose=verbose)
            else:
                out = randomize_d1(N, edges_i, degrees, rng)
                info = _empty_info()
        elif d_val == 1.5:
            out, info = randomize_d15(N, edges_i, degrees, rng, rewiring_coeff,
                                      method=method, tol=tol, mixing_coeff=mixing_coeff,
                                      verbose=verbose)
        elif d_val == 2.0:
            if simple:
                out, info = randomize_d2_mixed(N, edges_i, degrees, rng,
                                               mixing_coeff=mixing_coeff, verbose=verbose)
            else:
                out = randomize_d2(N, edges_i, degrees, rng)
                info = _empty_info()
        else:
            out, info = randomize_d25(N, edges_i, degrees, rng, rewiring_coeff,
                                      method=method, tol=tol, mixing_coeff=mixing_coeff,
                                      verbose=verbose)

        # Safety net: every path keeps the number of edges
        if out.shape != (M, 2):
            raise RuntimeError(
                f"Internal error: the output has shape {out.shape}, but the input has "
                f"shape {edges_i.shape}."
            )

        status = info.pop("_status", None)
        if status == "no_rewirable_pair":
            constraint = "degree sequence" if d_val in (1.0, 1.5) else "joint degree matrix"
            warnings.warn(
                f"No pair of edges can be swapped while preserving the {constraint}; "
                "no swaps were performed.",
                UserWarning, stacklevel=2,
            )
        elif status == "max_draws":
            warnings.warn(
                "Swappable pairs of edges are very rare in this graph, so the swaps "
                "stopped before the planned number of attempts.",
                UserWarning, stacklevel=2,
            )

        results.append(out)
        infos.append(info)

    if return_info:
        if num == 1:
            return results[0], infos[0]
        return results, infos
    return results[0] if num == 1 else results


__all__ = [
    "read_network",
    "write_network",
    "randomize",
    "randomize_d1_exact",
    "randomize_d2_exact",
    "to_networkx",
    "to_igraph",
    "compare",
    "compare_multiple",
]
