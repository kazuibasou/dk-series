"""
Comparison of the statistics of an original network and randomized networks.

compare() and compare_multiple() measure four distances (primes denote the
randomized network):

- degree_dist_l1 = sum_k |P'(k) - P(k)|, for the degree distributions P(k).
- jdm_l1 = sum_{k,l} |P'(k, l) - P(k, l)|, for the joint degree
  distributions P(k, l).
- ddcc_l1 = sum_k |c'(k) - c(k)| / sum_k c(k), for the degree-dependent
  clustering coefficients c(k).
- avg_cc_l1 = |c_avg' - c_avg| / c_avg, for the average clustering
  coefficients c_avg.

See compare() for the definitions.
"""
import numpy as np
from ._core import _compute_degrees
from ._numba_core import triangles_per_class


# -----------------------------------------------------------------------
# Statistics
# -----------------------------------------------------------------------

def compute_degree_dist(N, degrees):
    """
    Compute the degree distribution P(k) = N_k / N.

    Parameters
    ----------
    N : int
        Number of nodes.
    degrees : ndarray of shape (N,)
        Degree of each node.

    Returns
    -------
    ks : ndarray
        Degrees 0..max_k.
    pk : ndarray
        pk[k] = N_k / N, where N_k is the number of nodes of degree k.
    """
    max_k = int(degrees.max())
    N_k = np.zeros(max_k + 1, dtype=np.int64)
    for k in degrees:
        N_k[int(k)] += 1
    ks = np.arange(max_k + 1)
    pk = N_k / N
    return ks, pk


def compute_jdm_normalized(edges, degrees):
    """
    Compute the joint degree distribution P(k, l).

    Each edge (u, v) is counted in both directions, once as
    (deg(u), deg(v)) and once as (deg(v), deg(u)), and the counts are
    divided by their total 2M. P(k, l) is symmetric and sums to 1.

    Returns
    -------
    jdm_norm : dict
        jdm_norm[(k, l)] = P(k, l), for the pairs (k, l) that occur.
    total : int
        Sum of the counts, 2M.
    """
    jdm = {}
    for u, v in edges:
        k, l = int(degrees[u]), int(degrees[v])
        jdm[(k, l)] = jdm.get((k, l), 0) + 1
        jdm[(l, k)] = jdm.get((l, k), 0) + 1

    total = sum(jdm.values())
    jdm_norm = {kl: cnt / total for kl, cnt in jdm.items()} if total > 0 else jdm
    return jdm_norm, total


# -----------------------------------------------------------------------
# Distances
# -----------------------------------------------------------------------

def _l1_degree_dist(pk_orig, pk_rand):
    """L1 distance sum_k |pk_rand[k] - pk_orig[k]|; the shorter array is padded with zeros."""
    max_k = max(len(pk_orig), len(pk_rand))
    a = np.zeros(max_k)
    b = np.zeros(max_k)
    a[:len(pk_orig)] = pk_orig
    b[:len(pk_rand)] = pk_rand
    return float(np.sum(np.abs(a - b)))


def _l1_jdm(jdm_orig, jdm_rand):
    """L1 distance sum_{k,l} |P'(k, l) - P(k, l)| over the pairs (k, l) in either dict."""
    all_keys = set(jdm_orig.keys()) | set(jdm_rand.keys())
    dist = 0.0
    for key in all_keys:
        dist += abs(jdm_orig.get(key, 0.0) - jdm_rand.get(key, 0.0))
    return float(dist)


def _triangle_counts(N, orig_edges, rand_edges, deg_orig, deg_rand):
    """
    Return (tri_orig, tri_rand), the numbers T_k and T'_k of triangles
    summed over the nodes of degree k (triangles_per_class) in the original
    and the randomized network, as int64 arrays of length
    max(largest degree in either network) + 1.
    """
    k_size = int(max(deg_orig.max(), deg_rand.max())) + 1
    tri_orig = triangles_per_class(N, orig_edges, deg_orig, k_size)
    tri_rand = triangles_per_class(N, rand_edges, deg_rand, k_size)
    return tri_orig, tri_rand


def _l1_ddcc_normalized(tri_orig, tri_rand, deg_orig, deg_rand):
    """
    Relative L1 distance sum_k |c'(k) - c(k)| / sum_k c(k).

    c(k) = coeff[k] * T_k, where T_k = tri_orig[k] is the number of
    triangles summed over the nodes of degree k (_triangle_counts) and
    coeff[k] = 2 / (k (k - 1)) / N_k for k >= 2 with N_k > 0 (0 otherwise),
    with N_k the number of nodes of degree k; c'(k) is defined in the same
    way for the randomized network. The sums run over k >= 2 in increasing
    order. If both networks have the same N_k, the term of class k is
    computed as coeff[k] * |T'_k - T_k|, which is the expression that the
    rewiring of randomize() evaluates for d = 1.5 and 2.5, so that the
    result equals its D. If sum_k c(k) == 0 (the original network has no
    triangles), return 0.0 when the numerator is also 0 (no triangles in
    either network) and inf otherwise.
    """
    k_size = len(tri_orig)
    nk_orig = np.bincount(deg_orig, minlength=k_size)
    nk_rand = np.bincount(deg_rand, minlength=k_size)
    diff = 0.0
    norm = 0.0
    for k in range(2, k_size):
        c_orig = 2.0 / (k * (k - 1)) / nk_orig[k] if nk_orig[k] > 0 else 0.0
        c_rand = 2.0 / (k * (k - 1)) / nk_rand[k] if nk_rand[k] > 0 else 0.0
        t_orig = int(tri_orig[k])
        t_rand = int(tri_rand[k])
        if c_orig == c_rand:
            diff += float(c_orig * abs(t_rand - t_orig))
        else:
            diff += float(abs(c_rand * t_rand - c_orig * t_orig))
        norm += float(c_orig * t_orig)
    if norm == 0:
        return 0.0 if diff == 0 else float('inf')
    return diff / norm


def _avg_cc_relative(tri_orig, tri_rand):
    """
    Relative absolute difference |c_avg' - c_avg| / c_avg of the average
    clustering coefficients.

    With w_k = 2 / (k (k - 1)) and T_k = tri_orig[k] the number of
    triangles summed over the nodes of degree k (_triangle_counts), the
    average clustering coefficient of a network with N nodes satisfies
    N c_avg = sum_{k >= 2} w_k T_k, whatever its degree sequence, and
    likewise for c_avg' with T'_k = tri_rand[k]. Both networks have the same
    N, so the result is |s| / norm with the sums over k >= 2 in increasing
    order

        s = sum_k w_k * (T_k - T'_k),    norm = sum_k w_k * T_k,

    where each integer difference T_k - T'_k is formed before it is
    multiplied by w_k. These are the terms that the rewiring of randomize()
    evaluates for d = 2.1. Its output has the degrees of the original
    network, and the classes that no node has, which the rewiring skips,
    add exact zeros here, so that the result equals its D. If norm == 0
    (the original network has no triangles), return 0.0 when s is also 0
    (no triangles in either network) and inf otherwise.
    """
    s = 0.0
    norm = 0.0
    for k in range(2, len(tri_orig)):
        w = 2.0 / (k * (k - 1))
        t_orig = int(tri_orig[k])
        t_rand = int(tri_rand[k])
        s += w * (t_orig - t_rand)
        norm += w * t_orig
    dist = abs(s)
    if norm == 0:
        return 0.0 if dist == 0 else float('inf')
    return dist / norm


def _as_edge_array(edges, name):
    """
    Return edges as a C-contiguous int64 array of shape (M, 2), M >= 1.

    Raises ValueError if the shape is not (M, 2), if there are no rows or if
    an index is negative, and TypeError if the entries are not integers.
    """
    arr = np.asarray(edges)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"{name} must be an array of shape (M, 2); got an array of shape {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one edge")
    if arr.dtype.kind not in "iu":
        raise TypeError(
            f"{name} must contain integer node indices; got dtype {arr.dtype}"
        )
    if arr.min() < 0:
        raise ValueError(
            f"{name} must contain non-negative node indices; got {int(arr.min())}"
        )
    if arr.dtype.kind == "u" and arr.max() > np.iinfo(np.int64).max:
        raise ValueError(
            f"{name} must contain node indices at most {np.iinfo(np.int64).max}; "
            f"got {int(arr.max())}"
        )
    return np.ascontiguousarray(arr, dtype=np.int64)


# -----------------------------------------------------------------------
# Public functions
# -----------------------------------------------------------------------

def compare(orig_edges, rand_edges, verbose=True):
    """
    Compare the statistics of an original network and a randomized network.

    Both networks are taken to have the nodes 0..N-1, where N is the largest
    node index in ``orig_edges`` and ``rand_edges`` plus 1. Nodes without
    edges have degree 0. Primes denote the randomized network.

    - degree_dist_l1 = sum_k |P'(k) - P(k)|, where P(k) = N_k / N and N_k is
      the number of nodes of degree k. Range [0, 2].
    - jdm_l1 = sum_{k,l} |P'(k, l) - P(k, l)|, where P(k, l) is the joint
      degree distribution: each of the M edges of a network is counted in
      both directions, as (k, l) and as (l, k), and the counts are divided
      by 2M. Range [0, 2].
    - ddcc_l1 = sum_k |c'(k) - c(k)| / sum_k c(k), where c(k) is the average
      local clustering coefficient of the nodes of degree k (0 for k < 2 and
      for degrees that no node has). The sums run over all degrees that occur
      in either network. Range [0, inf) if the original network has
      triangles. If it has none (sum_k c(k) = 0), ddcc_l1 is 0.0 when the
      randomized network has no triangles either, and inf otherwise.
      c(k) is computed as 2 T_k / (k (k - 1) N_k) from the number T_k of
      triangles summed over the nodes of degree k, in the same way as the
      rewiring of randomize(); for an output of randomize() with d = 1.5 or
      2.5, ddcc_l1 therefore equals info['final_distance'].
    - avg_cc_l1 = |c_avg' - c_avg| / c_avg, the relative absolute difference
      of the average clustering coefficients. c_avg = (1/N) sum_v c_v, where
      c_v = 2 t_v / (k_v (k_v - 1)) is the local clustering coefficient of
      node v, k_v is its degree, t_v is the number of triangles that
      contain v, and c_v = 0 if k_v < 2 (networkx.average_clustering with
      the default count_zeros=True). Both networks have the same N, so
      avg_cc_l1 does not depend on N. Range [0, inf) if the original
      network has triangles. If it has none (c_avg = 0), avg_cc_l1 is 0.0
      when the randomized network has no triangles either, and inf
      otherwise. N c_avg is computed as sum_{k >= 2} 2 T_k / (k (k - 1))
      from the same T_k as c(k), in the same way as the rewiring of
      randomize(); for an output of randomize() with d = 2.1, avg_cc_l1
      therefore equals info['final_distance'].

    Multigraphs, such as the output of randomize() with simple=False, are
    measured with the same definitions. Degrees and P(k, l) count multi-edges
    with their multiplicity, and a self-loop adds 2 to the degree of its
    node. The local clustering coefficient of a node of degree k >= 2 is
    2 t / (k (k - 1)), where t is the number of triangles at the node, and a
    triangle whose three edges have multiplicities m1, m2 and m3 is counted
    m1 * m2 * m3 times. Self-loops are not part of any triangle. In a
    multigraph, c(k) and c_avg can therefore exceed 1.

    Parameters
    ----------
    orig_edges : array_like of int, shape (M, 2)
        Edges of the original network, with node indices 0..N-1.
    rand_edges : array_like of int, shape (M', 2)
        Edges of the randomized network, with node indices 0..N-1.
    verbose : bool, optional
        If True (default), print the four distances.

    Returns
    -------
    result : dict
        'degree_dist_l1', 'jdm_l1', 'ddcc_l1' and 'avg_cc_l1', in this
        order, as floats.

    Raises
    ------
    TypeError
        If an edge array does not contain integers.
    ValueError
        If an edge array does not have shape (M, 2), has no rows or
        contains a negative index.
    """
    orig_edges = _as_edge_array(orig_edges, "orig_edges")
    rand_edges = _as_edge_array(rand_edges, "rand_edges")
    N_orig = int(orig_edges.max()) + 1
    N_rand = int(rand_edges.max()) + 1
    N = max(N_orig, N_rand)

    deg_orig = _compute_degrees(N, orig_edges)
    deg_rand = _compute_degrees(N, rand_edges)

    # --- degree distribution ---
    _, pk_orig = compute_degree_dist(N, deg_orig)
    _, pk_rand = compute_degree_dist(N, deg_rand)
    d_pk = _l1_degree_dist(pk_orig, pk_rand)

    # --- joint degree distribution ---
    jdm_orig, _ = compute_jdm_normalized(orig_edges, deg_orig)
    jdm_rand, _ = compute_jdm_normalized(rand_edges, deg_rand)
    d_jdm = _l1_jdm(jdm_orig, jdm_rand)

    # --- degree-dependent and average clustering coefficients ---
    tri_orig, tri_rand = _triangle_counts(N, orig_edges, rand_edges, deg_orig, deg_rand)
    d_ddcc = _l1_ddcc_normalized(tri_orig, tri_rand, deg_orig, deg_rand)
    d_avg_cc = _avg_cc_relative(tri_orig, tri_rand)

    result = {
        'degree_dist_l1': d_pk,
        'jdm_l1':         d_jdm,
        'ddcc_l1':        d_ddcc,
        'avg_cc_l1':      d_avg_cc,
    }

    if verbose:
        print("=" * 50)
        print("  Comparison results")
        print("=" * 50)
        print(f"  Degree dist.  P(k)   L1 : {d_pk:.6f}")
        print(f"  Joint deg.    P(k,l) L1 : {d_jdm:.6f}")
        print(f"  DDCC          c(k)   L1 : {d_ddcc:.6f}  (normalized)")
        print(f"  Avg. clust.   c_avg  L1 : {d_avg_cc:.6f}  (normalized)")
        print("=" * 50)

    return result


def compare_multiple(orig_edges, rand_edges_list, verbose=True):
    """
    Compare an original network with several randomized networks.

    compare() is applied to each randomized network, and the mean and the
    standard deviation of each distance over the samples are returned. The
    standard deviation is the population standard deviation (ddof=0).

    The distances are those of compare(). Primes denote a randomized
    network. For each randomized network, N is the largest node index in
    orig_edges and in that network's edge array, plus 1.

    - degree_dist_l1 = sum_k |P'(k) - P(k)|, with P(k) = N_k / N.
      Range [0, 2].
    - jdm_l1 = sum_{k,l} |P'(k, l) - P(k, l)|, where each of the M edges of
      a network is counted in both directions and the counts are divided by
      2M. Range [0, 2].
    - ddcc_l1 = sum_k |c'(k) - c(k)| / sum_k c(k). Range [0, inf) if the
      original network has triangles. If it has none, ddcc_l1 is 0.0 for a
      randomized network without triangles and inf for one with triangles.
      If any sample gives inf, the mean of ddcc_l1 is inf and its standard
      deviation is nan.
    - avg_cc_l1 = |c_avg' - c_avg| / c_avg, for the average clustering
      coefficients c_avg (c_v = 0 for the nodes of degree less than 2).
      Range [0, inf) if the original network has triangles. If it has
      none, avg_cc_l1 is 0.0 for a randomized network without triangles
      and inf for one with triangles. If any sample gives inf, the mean of
      avg_cc_l1 is inf and its standard deviation is nan.

    Multigraphs are measured as in compare(): multi-edges count with their
    multiplicity, a self-loop adds 2 to the degree of its node and is not
    part of any triangle, and c(k) and c_avg can exceed 1.

    Parameters
    ----------
    orig_edges : array_like of int, shape (M, 2)
        Edges of the original network.
    rand_edges_list : list of ndarray, or ndarray
        Edge arrays of shape (M', 2) of the randomized networks, e.g. as
        returned by randomize() with num > 1. A single 2-D array, as
        returned by randomize() with num=1, is treated as one sample.
    verbose : bool, optional
        If True (default), print the mean and the standard deviation of each
        distance.

    Returns
    -------
    summary : dict
        summary[key] = {'mean': float, 'std': float} for each key of
        compare(): 'degree_dist_l1', 'jdm_l1', 'ddcc_l1' and 'avg_cc_l1'.
    results : list of dict
        The result of compare() for each randomized network.

    Raises
    ------
    ValueError
        If rand_edges_list contains no edge arrays, or as in compare().
    TypeError
        As in compare().
    """
    if isinstance(rand_edges_list, np.ndarray) and rand_edges_list.ndim == 2:
        rand_edges_list = [rand_edges_list]
    rand_edges_list = list(rand_edges_list)
    if len(rand_edges_list) == 0:
        raise ValueError("rand_edges_list must contain at least one edge array")

    results = [compare(orig_edges, e, verbose=False) for e in rand_edges_list]
    keys = results[0].keys()
    summary = {}
    for k in keys:
        vals = [r[k] for r in results]
        mean = float(np.mean(vals))
        # If a value is inf, the deviations contain inf - inf, so std is nan;
        # the RuntimeWarning for this is suppressed
        with np.errstate(invalid="ignore"):
            std = float(np.std(vals))
        summary[k] = {'mean': mean, 'std': std}

    if verbose:
        n = len(rand_edges_list)
        print("=" * 55)
        print(f"  Comparison results (mean ± std over {n} samples)")
        print("=" * 55)
        print(f"  Degree dist.  P(k)   L1 : "
              f"{summary['degree_dist_l1']['mean']:.6f} "
              f"± {summary['degree_dist_l1']['std']:.6f}")
        print(f"  Joint deg.    P(k,l) L1 : "
              f"{summary['jdm_l1']['mean']:.6f} "
              f"± {summary['jdm_l1']['std']:.6f}")
        print(f"  DDCC          c(k)   L1 : "
              f"{summary['ddcc_l1']['mean']:.6f} "
              f"± {summary['ddcc_l1']['std']:.6f}  (normalized)")
        print(f"  Avg. clust.   c_avg  L1 : "
              f"{summary['avg_cc_l1']['mean']:.6f} "
              f"± {summary['avg_cc_l1']['std']:.6f}  (normalized)")
        print("=" * 55)

    return summary, results
