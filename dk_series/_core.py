"""
Randomization algorithms of the dK-series.

The swap-based mixing for d = 1 and d = 2 (simple graphs) and the rewiring
toward a target clustering statistic, the degree-dependent clustering
coefficient c(k) for d = 1.5 and d = 2.5 and the average clustering
coefficient for d = 2.1, use the Numba kernels of _numba_core. Everything
else, including the exact samplers for d = 1 and d = 2 and the multigraph
versions for simple=False, runs in Python and NumPy.
"""
import math
from fractions import Fraction

import numpy as np

from ._numba_core import (
    triangles_per_class, mixing_loop, rewiring_loop_d15, rewiring_loop_d21, rewiring_loop_d25,
    DRAW_CAP_FACTOR, T0_PROPOSALS,
    STATUS_MAX_ATTEMPTS, STATUS_TOLERANCE, STATUS_NO_PAIR, STATUS_MAX_DRAWS,
    METHOD_GREEDY, METHOD_STRICT, METHOD_ANNEALING,
)


# -----------------------------------------------------------------------
# Common utilities
# -----------------------------------------------------------------------

def _compute_degrees(N, edges):
    """
    Return the degree of each node 0..N-1 as an int64 array.

    Each row (u, v) of edges adds 1 to the degree of u and 1 to the degree
    of v. A self-loop therefore adds 2, and every copy of a multi-edge is
    counted.
    """
    degrees = np.zeros(N, dtype=np.int64)
    for u, v in edges:
        degrees[u] += 1
        degrees[v] += 1
    return degrees


def _compute_jdm(N, edges, degrees):
    """
    Return the joint degree matrix (JDM) as a dict.

    Each edge (u, v) adds 1 to jdm[(deg u, deg v)] and 1 to
    jdm[(deg v, deg u)]. Thus, for k != l, jdm[(k, l)] = jdm[(l, k)] is the
    number of edges between nodes of degree k and nodes of degree l, and
    jdm[(k, k)] is twice the number of edges between two nodes of degree k.
    Every copy of a multi-edge is counted. A self-loop at a node of degree k
    adds 2 to jdm[(k, k)], so it is counted like an edge between two nodes
    of degree k. Pairs (k, l) without edges are not stored. The argument N
    is not used.
    """
    jdm = {}
    for u, v in edges:
        k = int(degrees[u])
        l = int(degrees[v])
        jdm[(k, l)] = jdm.get((k, l), 0) + 1
        jdm[(l, k)] = jdm.get((l, k), 0) + 1
    return jdm


def _compute_ddcc(N, edges, degrees, max_k):
    """
    Return the degree-dependent clustering coefficient c(k) and the number
    of nodes of each degree.

    c(k) = (1 / N_k) * sum over the nodes v of degree k of 2 t_v / (k (k - 1)),
    where N_k is the number of nodes of degree k and t_v is the number of
    triangles that contain v. c(k) = 0 if k < 2 or N_k = 0.

    Multigraphs are measured as follows. t_v is the sum, over all pairs of
    entries u, w in the neighbor list of v such that u, v and w are
    distinct, of the number of edges between u and w. The neighbor list of
    v contains a neighbor once per edge, so multi-edges are counted with
    multiplicity. A self-loop adds 2 to the degree (see _compute_degrees)
    but never forms a counted pair. In a multigraph, c(k) can exceed 1.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
    degrees : ndarray (N,)
        Degrees of the nodes, as returned by _compute_degrees.
    max_k : int
        Largest degree to report; at least degrees.max().

    Returns
    -------
    ddcc : ndarray (max_k+1,)
        ddcc[k] = c(k).
    N_k  : ndarray (max_k+1,)
        N_k[k] = number of nodes of degree k.
    """
    k_size = max_k + 1
    ddcc = np.zeros(k_size, dtype=np.float64)
    N_k = np.zeros(k_size, dtype=np.int64)

    # Neighbor lists: a node appears once per edge, so a multi-edge appears
    # several times, and a self-loop (v, v) adds v twice to the list of v.
    nlist = [[] for _ in range(N)]
    for u, v in edges:
        nlist[u].append(int(v))
        nlist[v].append(int(u))

    for v in range(N):
        k = int(degrees[v])
        N_k[k] += 1
        if k < 2:
            continue
        neighbors = nlist[v]
        cc = 0.0
        for i in range(len(neighbors) - 1):
            u = neighbors[i]
            for j in range(i + 1, len(neighbors)):
                w = neighbors[j]
                if v != u and v != w and u != w:
                    # number of edges between u and w, with multiplicity
                    cc += 2 * nlist[u].count(w)
        cc /= k * (k - 1)
        ddcc[k] += cc

    for k in range(2, k_size):
        if N_k[k] > 0:
            ddcc[k] /= N_k[k]

    return ddcc, N_k


# -----------------------------------------------------------------------
# d = 0
# -----------------------------------------------------------------------

def randomize_d0(N, M, rng, simple=False):
    """
    d = 0: random graph with N nodes and M edges.

    simple=False: the two end nodes of each edge are drawn independently and
    uniformly from 0..N-1, so the output may contain self-loops and
    multi-edges.
    simple=True: uniform sample of the simple graphs with N nodes and M
    edges (Erdős–Rényi G(N, M)), drawn by rejection sampling: node pairs are
    drawn uniformly, and self-loops and pairs that are already edges are
    rejected.

    Returns
    -------
    edges : ndarray (M, 2)

    Raises
    ------
    ValueError
        If simple=True and M > N (N - 1) / 2.
    """
    if not simple:
        u = rng.integers(0, N, size=M)
        v = rng.integers(0, N, size=M)
        return np.stack([u, v], axis=1).astype(np.int64)

    if M > N * (N - 1) // 2:
        raise ValueError(
            f"A simple graph with {N} nodes has at most {N*(N-1)//2} edges; got M = {M}."
        )

    # Erdős–Rényi G(N, M) by rejection sampling.
    edge_set = set()
    result = []
    while len(result) < M:
        u = int(rng.integers(0, N))
        v = int(rng.integers(0, N))
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        if key in edge_set:
            continue
        edge_set.add(key)
        result.append((u, v))
    return np.array(result, dtype=np.int64)


# -----------------------------------------------------------------------
# d = 1, simple=False: configuration model (multigraph)
# -----------------------------------------------------------------------

def randomize_d1(N, edges, degrees, rng):
    """
    d = 1, multigraph version: configuration model.

    Node v gets degrees[v] stubs. All stubs are shuffled uniformly and paired
    in order. The degree sequence is preserved, and the output may contain
    self-loops and multi-edges. For a simple graph with the same degrees, use
    randomize(edges, d=1, simple=True).

    Returns
    -------
    edges : ndarray (M, 2)
    """
    stub_list = np.repeat(np.arange(N, dtype=np.int64), degrees)
    rng.shuffle(stub_list)
    M = len(stub_list) // 2
    return stub_list.reshape(-1, 2)[:M]


# -----------------------------------------------------------------------
# d = 1, simple graphs: sampler of Del Genio et al. (2010)
# -----------------------------------------------------------------------

def _is_graphical(res_deg):
    """
    Return True if the degree sequence is graphical (Erdős–Gallai theorem),
    that is, if some simple graph has these degrees.

    res_deg : ndarray of int. Only the positive entries are used, so entries
    equal to 0 are allowed and negative entries are ignored.

    Vectorized; O(n log n) time for n positive entries.
    """
    d = np.sort(res_deg[res_deg > 0])[::-1].astype(np.int64)
    n = len(d)
    if n == 0:
        return True
    if d.sum() % 2 != 0:
        return False

    # Prefix sums, and suffix sums suffix_sum[j] = d[j] + ... + d[n-1]
    cumsum = np.cumsum(d)
    suffix_sum = np.empty(n + 1, dtype=np.int64)
    suffix_sum[n] = 0
    suffix_sum[:-1] = np.cumsum(d[::-1])[::-1]

    # For each k (0-based), j is the first index greater than k with
    # d[j] <= k+1 (n if there is none), so that
    # sum_{i > k} min(k+1, d[i]) = (j-k-1)*(k+1) + suffix_sum[j].
    # -d is non-decreasing, so searchsorted returns the first index with
    # -d[j] >= -(k+1), that is, d[j] <= k+1.
    k = np.arange(n, dtype=np.int64)
    j_full = np.searchsorted(-d, -(k + 1), side='left')
    j = np.maximum(j_full, k + 1)

    # Erdős–Gallai: cumsum[k] <= k*(k+1) + (j-k-1)*(k+1) + suffix_sum[j]
    rhs = k * (k + 1) + (j - k - 1) * (k + 1) + suffix_sum[j]
    return bool(np.all(cumsum <= rhs))


def randomize_d1_exact(N, edges, degrees, rng):
    """
    Draw a simple graph with the given degree sequence by the sequential
    algorithm of Del Genio et al. (2010).

    The output has exactly the given degrees, but in general it is not a
    uniform sample of the graphs with these degrees: different graphs can be
    drawn with different probabilities. log_weight is the logarithm of the
    importance-sampling weight of the output; averages weighted by
    exp(log_weight) estimate averages over the uniform distribution.
    By default, randomize(edges, d=1) applies degree-preserving edge swaps
    to this output.

    degrees must have length N, and the degree sequence must be graphical
    (some simple graph has these degrees); otherwise ValueError is raised.
    The output is a simple graph.

    Reference:
        C. I. Del Genio, H. Kim, Z. Toroczkai, K. E. Bassler,
        "Efficient and exact sampling of simple graphs with given
        arbitrary degree sequence", PLoS ONE 5(4), e10012 (2010)

    Algorithm:
        1. Take a node with the largest residual degree as the hub.
        2. The first edge of the hub may go to any other node with a
           positive residual degree (Corollary 1).
        3. For each later edge of the hub, with d_rem the residual degree of
           the hub, a candidate v is allowed if the star-constrained test of
           Theorem 2 holds: join the hub to v and its other d_rem - 1 stubs
           to the leftmost candidates other than v (those with the largest
           residual degrees); the resulting residual sequence must be
           graphical (Erdős–Gallai). Nodes already joined to the hub are not
           candidates. The allowed set is a prefix of the candidates in
           order of non-increasing residual degree (Theorem 3), so the last
           candidate is tested first and, if it is not allowed, the size of
           the allowed set is found by bisection.
        4. Join the hub to a node drawn uniformly from the allowed set, and
           repeat until the hub has no residual stubs.
        5. Repeat with a new hub until all residual degrees are 0.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
        Not used.
    degrees : ndarray (N,)
        Degree of each node.
    rng : numpy.random.Generator
        Only rng.integers is used.

    Returns
    -------
    edges_out : ndarray (M, 2)
        Each row is (smaller node index, larger node index).
    log_weight : float
        Logarithm of the sample weight,
        log w = sum_i [ sum_j log|A_{i,j}| - log(d_i!) ],
        where i runs over the hubs, |A_{i,j}| is the size of the allowed set
        for the j-th edge of hub i, and d_i is the residual degree of hub i
        when it is selected. The weights span many orders of magnitude, so
        they are returned as logarithms.

    Raises
    ------
    ValueError
        If degrees does not have length N, has a negative entry, or is not
        graphical.
    """
    if len(degrees) != N:
        raise ValueError(
            f"degrees must have length N = {N}; got length {len(degrees)}"
        )
    res_deg = degrees.copy().astype(np.int64)
    if np.any(res_deg < 0) or not _is_graphical(res_deg):
        raise ValueError(
            "The degree sequence is not graphical: no simple graph has these degrees."
        )
    result_edges = []
    log_weight = 0.0

    active = set(v for v in range(N) if res_deg[v] > 0)

    while active:
        # The hub is a node with the largest residual degree.
        hub = max(active, key=lambda v: res_deg[v])
        d_hub_initial = int(res_deg[hub])

        # Candidates in order of non-increasing residual degree, sorted once
        # per hub. While the hub is processed, only the chosen nodes change
        # their residual degrees, and they are removed from the list, so the
        # order stays valid.
        cand_arr = np.array([v for v in active if v != hub], dtype=np.int64)
        order = np.argsort(-res_deg[cand_arr])
        candidates = list(cand_arr[order])

        first_step = True

        while res_deg[hub] > 0:
            n_cand = len(candidates)

            if first_step:
                # Corollary 1: the hub has the largest residual degree and no
                # forbidden node, so every candidate is allowed.
                lo = n_cand
                first_step = False
            else:
                d_rem = int(res_deg[hub])
                if n_cand <= d_rem:
                    # All candidates are in the leftmost adjacency set, which
                    # is always allowed (Theorem 2).
                    lo = n_cand
                else:
                    # Star-constrained test (Theorem 2). The tested candidate v
                    # is always at a position >= d_rem, so the leftmost
                    # d_rem - 1 candidates other than v are
                    # candidates[:d_rem - 1] for every tested v. base holds the
                    # residual degrees after joining the hub to these
                    # candidates, with the hub at 0; testing v lowers base[v]
                    # by 1. Nodes already joined to the hub are not in
                    # candidates, so they are never joined again.
                    base = res_deg.copy()
                    base[hub] = 0
                    if d_rem > 1:
                        base[np.array(candidates[:d_rem - 1], dtype=np.int64)] -= 1

                    # The allowed set is a prefix of candidates (Theorem 3):
                    # if the last candidate is allowed, all are.
                    v_last = candidates[-1]
                    base[v_last] -= 1
                    ok_last = _is_graphical(base)
                    base[v_last] += 1

                    if ok_last:
                        lo = n_cand
                    else:
                        # Bisection for the size of the allowed set. The first
                        # d_rem candidates are allowed (Theorem 2), and the
                        # last one is not, so hi = n_cand - 1.
                        lo, hi = d_rem, n_cand - 1
                        while lo < hi:
                            mid = (lo + hi) // 2
                            v = candidates[mid]
                            base[v] -= 1
                            ok = _is_graphical(base)
                            base[v] += 1
                            if ok:
                                lo = mid + 1
                            else:
                                hi = mid

            if lo == 0:
                # Does not occur for a graphical degree sequence.
                raise RuntimeError(
                    f"Internal error: node {hub} has {int(res_deg[hub])} unmatched "
                    "stub(s), but no node can be joined to it."
                )

            # Weight: size of the allowed set
            log_weight += np.log(lo)

            # Draw a node uniformly from candidates[:lo] and remove it from
            # the list (no multi-edges; the order of the rest is kept).
            a_idx = int(rng.integers(0, lo))
            a = candidates[a_idx]
            del candidates[a_idx]

            # Add the edge and update the residual degrees.
            result_edges.append([min(hub, a), max(hub, a)])
            res_deg[hub] -= 1
            res_deg[a] -= 1

            if res_deg[a] == 0:
                active.discard(a)

        active.discard(hub)
        # Divide the weight by d_hub_initial!
        if d_hub_initial > 1:
            log_weight -= np.sum(np.log(np.arange(1, d_hub_initial + 1)))

    edges_out = (
        np.array(result_edges, dtype=np.int64)
        if result_edges
        else np.empty((0, 2), dtype=np.int64)
    )
    return edges_out, log_weight


# -----------------------------------------------------------------------
# d = 2, simple graphs: sampler of Bassler et al. (2015)
# -----------------------------------------------------------------------

def _is_bigraphical(s, t):
    """
    Return True if the pair of degree sequences (s, t) is bigraphical
    (Gale–Ryser theorem), that is, if some simple bipartite graph has
    degrees s on one side and t on the other.

    s, t : ndarrays of int. Only the positive entries are used.

    Condition: sum(s) == sum(t) and, with s sorted in non-increasing order,
    s_1 + ... + s_k <= sum_j min(k, t_j) for every k.
    """
    s = np.sort(s[s > 0])[::-1].astype(np.int64)
    t = np.sort(t[t > 0])[::-1].astype(np.int64)
    ns, nt = len(s), len(t)
    if ns == 0 or nt == 0:
        return (s.sum() == 0 and t.sum() == 0)
    if s.sum() != t.sum():
        return False

    # Gale–Ryser: sum_{i=1}^k s_i <= sum_j min(k, t_j) for all k.
    # suffix_t[j] = t[j] + ... + t[nt-1]
    suffix_t = np.zeros(nt + 1, dtype=np.int64)
    suffix_t[:-1] = np.cumsum(t[::-1])[::-1]

    cumsum_s = np.cumsum(s)
    k = np.arange(1, ns + 1, dtype=np.int64)
    # t is non-increasing, so j is the first index with t[j] <= k, and
    # sum_j min(k, t_j) = j*k + suffix_t[j].
    j = np.searchsorted(-t, -k, side='left')
    rhs = j * k + suffix_t[j]
    return bool(np.all(cumsum_s <= rhs))


def _triplet_graphical_bipartite(k_new, P_fixed, Q_fixed, eps, n_u, n_v):
    """
    Graphicality test for a partial bipartite degree sequence (Bassler et al.
    2015, Theorem 2).

    Return True if the triplet (P, Q, eps), with the value k_new appended to
    the P side, is graphical: some simple bipartite graph with eps edges has
    the fixed values as degrees of the fixed nodes. By Theorem 2, this holds
    if and only if the triplet has a balanced realization, in which the free
    nodes of each side share the remaining stubs as evenly as possible. The
    test therefore checks the caps and then applies Gale–Ryser to the
    balanced completion.

    The P side is the degree class of the current node and the Q side is the
    other class. Since _is_bigraphical is symmetric in its arguments, the
    same function serves a node in either class.

    Parameters
    ----------
    k_new    : value assigned to the current node (added to the P side)
    P_fixed  : values already fixed on the P side
    Q_fixed  : values already fixed on the Q side
    eps      : number of edges of the subgraph, J_{alpha, beta}
    n_u      : number of nodes on the P side
    n_v      : number of nodes on the Q side
    """
    sum_P = sum(P_fixed) + k_new
    n_A = len(P_fixed) + 1   # fixed nodes on the P side (with the current node)
    n_B = n_u - n_A           # free nodes on the P side
    eps_B = eps - sum_P       # stubs left for the free nodes on the P side

    if eps_B < 0:
        return False
    if n_B == 0:
        if eps_B != 0:
            return False
    else:
        if eps_B > n_B * n_v:
            return False
        if (eps_B + n_B - 1) // n_B > n_v:   # ceil(eps_B / n_B) > cap
            return False

    sum_Q = sum(Q_fixed)
    n_H = len(Q_fixed)        # fixed nodes on the Q side
    n_K = n_v - n_H           # free nodes on the Q side
    eps_K = eps - sum_Q       # stubs left for the free nodes on the Q side

    if eps_K < 0:
        return False
    if n_K == 0:
        if eps_K != 0:
            return False
    else:
        if eps_K > n_K * n_u:
            return False
        if (eps_K + n_K - 1) // n_K > n_u:   # ceil(eps_K / n_K) > cap
            return False

    # Balanced completion of the free nodes on the P side (B)
    if n_B > 0:
        f = eps_B // n_B
        c = eps_B % n_B
        B_bal = [f + 1] * c + [f] * (n_B - c)
    else:
        B_bal = []

    # Balanced completion of the free nodes on the Q side (K)
    if n_K > 0:
        f = eps_K // n_K
        c = eps_K % n_K
        K_bal = [f + 1] * c + [f] * (n_K - c)
    else:
        K_bal = []

    U = np.array(list(P_fixed) + [k_new] + B_bal, dtype=np.int64)
    V = np.array(list(Q_fixed) + K_bal, dtype=np.int64)
    return _is_bigraphical(U, V)


def _triplet_graphical_unipartite(k_new, P_fixed, eps_total, n_nodes):
    """
    Graphicality test for a partial degree sequence within one degree class:
    the balanced-completion test of Bassler et al. (2015, §3.1), based on
    Theorem 2, applied to the subgraph among the nodes of the class.

    Return True if, with the value k_new appended to P_fixed, the free nodes
    of the class can be given degrees so that the whole sequence is
    graphical. As in the bipartite case, the free nodes are given the
    balanced completion (values that differ by at most 1), and Erdős–Gallai
    is applied to the completed sequence.

    Parameters
    ----------
    k_new     : value assigned to the current node
    P_fixed   : values already fixed for other nodes of the class
    eps_total : sum of the degrees within the class,
                2 * J_{alpha,alpha} = jdm[(alpha, alpha)]
    n_nodes   : number of nodes in the class
    """
    sum_P = sum(P_fixed) + k_new
    n_A = len(P_fixed) + 1    # fixed nodes (with the current node)
    n_B = n_nodes - n_A       # free nodes
    remaining = eps_total - sum_P

    if remaining < 0:
        return False
    if n_B == 0:
        if remaining != 0:
            return False
        return _is_graphical(np.array(list(P_fixed) + [k_new], dtype=np.int64))

    if remaining > n_B * (n_nodes - 1):   # cap = n_nodes - 1 (no self-loops)
        return False
    if (remaining + n_B - 1) // n_B > n_nodes - 1:
        return False

    f = remaining // n_B
    c = remaining % n_B
    B_bal = [f + 1] * c + [f] * (n_B - c)

    full = np.array(list(P_fixed) + [k_new] + B_bal, dtype=np.int64)
    return _is_graphical(full)


def _randomize_bipartite_exact(nodes_u, nodes_v, deg_u, deg_v, rng):
    """
    Draw a simple bipartite graph with degrees deg_u on the nodes nodes_u
    and deg_v on the nodes nodes_v, by the sequential algorithm of Kim et al.
    (2012) applied to bipartite graphs (every edge goes from U to V).

    Reference:
        H. Kim, C. I. Del Genio, K. E. Bassler, Z. Toroczkai,
        "Constructing and sampling directed graphs with given degree
        sequences", New J. Phys. 14, 023012 (2012),
        doi:10.1088/1367-2630/14/2/023012

    The U nodes are processed one at a time in order of non-increasing
    degree, and each U node u is joined to all of its stubs before the next
    one is processed. Each edge of u goes to a V node drawn uniformly from
    the allowed set:
      - The first edge of u may go to any V node with a positive residual
        degree, because u has the largest degree among the U nodes that are
        not yet processed.
      - For a later edge, with d_rem the residual degree of u, a candidate j
        is allowed if the star-constrained test of Theorem 2 holds: join u
        to j and its other d_rem - 1 stubs to the leftmost candidates other
        than j (those with the largest residual degrees); the residual
        degrees of the unprocessed U nodes and of all V nodes must then
        satisfy Gale–Ryser. V nodes already joined to u are not candidates.
        The allowed set is a prefix of the candidates in order of
        non-increasing residual degree, so the last candidate is tested
        first and, if it is not allowed, the size of the allowed set is
        found by bisection.

    (deg_u, deg_v) must be bigraphical. The output has no multi-edges.

    Parameters
    ----------
    nodes_u, nodes_v : ndarray of int
        Node IDs of the two sides.
    deg_u : ndarray of int
        deg_u[i] is the degree of nodes_u[i].
    deg_v : ndarray of int
        deg_v[j] is the degree of nodes_v[j].
    rng : numpy.random.Generator
        Only rng.integers is used.

    Returns
    -------
    edges : list of (u, v) tuples
        u is a node of nodes_u and v a node of nodes_v.
    log_weight : float
        log w = sum_j log|A_j| - sum_u log(d_u!), where |A_j| is the size of
        the allowed set for the j-th edge and d_u is the degree of U node u.
        The factorial terms depend only on deg_u; they are kept because
        randomize_d2_exact calls this function with degree sequences that
        depend on the sampled degree spectra.

    Raises
    ------
    RuntimeError
        If (deg_u, deg_v) is not bigraphical: a U node has unmatched stubs
        but no candidate is left, or residual degrees other than 0 remain
        after every U node has been processed. Neither occurs for
        bigraphical input.
    """
    n_u = len(nodes_u)

    # Process the U nodes in order of non-increasing degree (needed for the
    # rule that every candidate is allowed for the first edge).
    sort_order = np.argsort(-deg_u.astype(np.int64))
    nodes_u = nodes_u[sort_order]
    res_u = deg_u[sort_order].copy().astype(np.int64)
    res_v = deg_v.copy().astype(np.int64)
    edges = []
    log_weight = 0.0

    for i in range(n_u):
        if res_u[i] == 0:
            continue
        d_i_initial = int(res_u[i])

        # Candidates: V nodes with a positive residual degree, in order of
        # non-increasing residual degree. While node i is processed, only the
        # chosen V nodes change their residual degrees, and they are removed
        # from the list, so the order stays valid.
        cand_idx = np.where(res_v > 0)[0]
        order = np.argsort(-res_v[cand_idx])
        candidates = list(cand_idx[order])
        # Residual degrees of the U nodes not yet processed (unchanged while
        # node i is processed)
        u_tail = res_u[i + 1:]

        first_step = True

        while res_u[i] > 0:
            n_cand = len(candidates)
            if n_cand == 0:
                raise RuntimeError(
                    f"No candidate is left for node {nodes_u[i]}, which has "
                    f"{int(res_u[i])} unmatched stub(s); the pair of degree "
                    "sequences is not bigraphical."
                )

            if first_step:
                lo = n_cand
                first_step = False
            else:
                d_rem = int(res_u[i])
                if n_cand <= d_rem:
                    # All candidates are in the leftmost set, which is always
                    # allowed (Theorem 2).
                    lo = n_cand
                else:
                    # Star-constrained test (Theorem 2). The tested candidate j
                    # is always at a position >= d_rem, so the leftmost
                    # d_rem - 1 candidates other than j are
                    # candidates[:d_rem - 1] for every tested j. base holds the
                    # V residual degrees after joining node i to these
                    # candidates; testing j lowers base[j] by 1.
                    base = res_v.copy()
                    if d_rem > 1:
                        base[np.array(candidates[:d_rem - 1], dtype=np.int64)] -= 1

                    # If the last candidate is allowed, all are.
                    j_last = candidates[-1]
                    base[j_last] -= 1
                    ok_last = _is_bigraphical(u_tail, base)
                    base[j_last] += 1

                    if ok_last:
                        lo = n_cand
                    else:
                        # Bisection: the first d_rem candidates are allowed,
                        # and the last one is not.
                        lo, hi = d_rem, n_cand - 1
                        while lo < hi:
                            mid = (lo + hi) // 2
                            j_mid = candidates[mid]
                            base[j_mid] -= 1
                            ok = _is_bigraphical(u_tail, base)
                            base[j_mid] += 1
                            if ok:
                                lo = mid + 1
                            else:
                                hi = mid

            log_weight += np.log(lo)
            a_idx = int(rng.integers(0, lo))
            j_chosen = candidates[a_idx]
            del candidates[a_idx]

            edges.append((nodes_u[i], nodes_v[j_chosen]))
            res_u[i] -= 1
            res_v[j_chosen] -= 1

        if d_i_initial > 1:
            log_weight -= np.sum(np.log(np.arange(1, d_i_initial + 1)))

    # For bigraphical input, every stub is matched at this point. Otherwise
    # residual degrees other than 0 can remain, e.g. if sum(deg_v) > sum(deg_u).
    if np.any(res_u != 0) or np.any(res_v != 0):
        raise RuntimeError(
            "Residual degrees other than 0 remain after every U node has been "
            "processed; the pair of degree sequences is not bigraphical."
        )

    return edges, log_weight


def _sample_degree_spectra(degrees, jdm, nodes_of_class, rng):
    """
    Draw a degree-spectra matrix for the joint degree matrix (Bassler et
    al. 2015, §3.1).

    The degree spectrum of node i gives, for each degree class beta, the
    number S_{beta,i} of edges between node i and nodes of degree beta.
    Nodes are processed in order of their index 0..N-1, and for each node i
    the classes beta with J_{d_i,beta} > 0 in increasing order:

    1. For each beta, the values k for which the subgraph between class d_i
       and class beta can still be completed (Theorem 2) form an interval
       [m*, M*] (Corollary 1). The interval depends only on the values
       already fixed for the nodes processed before i, so it is computed
       once per node and class, by bisection from the balanced value of
       node i.
    2. Let l be the residual degree of node i, and let [m, M] be [m*, M*]
       restricted to values at most l. With t and T the sums of m and M
       over the classes after beta, the value S_{beta,i} is drawn uniformly
       from [r, R], where r = max(m, l - T) and R = min(M, l - t).
    3. The log weight is increased by log(R - r + 1) (Eq. (5)).

    Every value drawn in this way keeps the joint degree matrix realizable
    (Theorem 3).

    Parameters
    ----------
    degrees : ndarray (N,)
    jdm : dict
        Joint degree matrix in the form returned by _compute_jdm.
    nodes_of_class : dict
        nodes_of_class[k] lists the nodes of degree k in increasing order.
    rng : numpy.random.Generator
        Only rng.integers is used.

    Returns
    -------
    spectra    : dict node_id -> dict beta -> int (nonzero values only)
    log_weight : float
        Logarithm of the spectra weight, Eq. (5).

    Raises
    ------
    RuntimeError
        If no value is feasible (r > R). This does not occur when the joint
        degree matrix is graphical (Theorem 3).
    """
    N = len(degrees)
    degree_classes = sorted(set(int(d) for d in degrees if d > 0))
    spectra = {v: {} for v in range(N)}
    log_weight = 0.0

    # Classes beta with J_{alpha,beta} > 0, in increasing order
    betas_of = {a: sorted(b for b in degree_classes if jdm.get((a, b), 0) > 0)
                for a in degree_classes}
    # Values fixed so far, per pair of classes, in processing order:
    # fixed_vals[(alpha, beta)] = [S_{beta,v} for v of degree alpha processed so far]
    fixed_vals = {(a, b): [] for a in degree_classes for b in betas_of[a]}

    for i in range(N):
        d_i = int(degrees[i])
        if d_i == 0:
            continue

        l = d_i  # residual degree of node i
        betas = betas_of[d_i]
        if not betas:
            continue
        n_alpha = len(nodes_of_class[d_i])

        # Step (iii).a.1: the interval [m*, M*] for each beta, without the
        # bound from the residual degree l
        intervals = {}
        for beta in betas:
            P_fixed = fixed_vals[(d_i, beta)]
            if d_i == beta:
                cap = n_alpha - 1
                eps = jdm.get((d_i, d_i), 0)

                def check(k, P_fixed=P_fixed, eps=eps):
                    return _triplet_graphical_unipartite(k, P_fixed, eps, n_alpha)
            else:
                cap = len(nodes_of_class[beta])
                eps = jdm.get((d_i, beta), 0)
                Q_fixed = fixed_vals[(beta, d_i)]

                def check(k, P_fixed=P_fixed, Q_fixed=Q_fixed, eps=eps, n_beta=cap):
                    return _triplet_graphical_bipartite(k, P_fixed, Q_fixed, eps, n_alpha, n_beta)

            eps_remaining = eps - sum(P_fixed)
            theo0 = min(cap, d_i, eps_remaining)
            if theo0 < 0:
                intervals[beta] = None
                continue

            # Start from k0, the balanced value of node i when it is treated
            # as a free node. If the current state is graphical, a balanced
            # realization exists (Theorem 2), and since the free nodes are
            # interchangeable, node i can take the value k0. Both ends of the
            # interval are then found by bisection.
            n_free = n_alpha - len(P_fixed)
            k0 = min(max(eps_remaining // n_free, 0), theo0)
            if check(k0):
                lo, hi = 0, k0           # check on [0, k0]: False...False True...True
                while lo < hi:
                    mid = (lo + hi) // 2
                    if check(mid):
                        hi = mid
                    else:
                        lo = mid + 1
                m_star = lo
                start = k0
            else:
                # Sequential search from k = 0 (not reached for a graphical
                # joint degree matrix)
                m_star = next((k for k in range(theo0 + 1) if check(k)), None)
                if m_star is None:
                    intervals[beta] = None
                    continue
                start = m_star
            lo, hi = start, theo0        # check on [start, theo0]: True...True False...False
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if check(mid):
                    lo = mid
                else:
                    hi = mid - 1
            intervals[beta] = (m_star, lo, cap, eps_remaining)

        def m_M(b, l_curr):
            """[m, M] for class b when node i has l_curr residual stubs."""
            iv = intervals[b]
            if iv is None:
                return 0, 0
            m_star, M_star, cap, eps_remaining = iv
            theo = min(cap, l_curr, eps_remaining)
            if theo < 0 or m_star > theo:
                return 0, 0
            return m_star, min(M_star, theo)

        # Process the classes beta in increasing order (§3.1, step (iii))
        for idx, beta in enumerate(betas):
            m_b, M_b = m_M(beta, l)
            # Step (iii).a.2: t = sum of m, T = sum of M over the later classes
            t = 0
            T = 0
            for b in betas[idx + 1:]:
                mb, Mb = m_M(b, l)
                t += mb
                T += Mb

            # Step (iii).a.3: bounds that leave a feasible budget for the
            # later classes
            r = max(m_b, l - T)
            R = min(M_b, l - t)

            # Step (iii).a.4: draw uniformly from [r, R]
            if r > R:
                raise RuntimeError(
                    f"No feasible number of edges between node {i} and degree class "
                    f"{beta} (r = {r} > R = {R}); the joint degree matrix is not "
                    "graphical."
                )
            elif r == R:
                val = r
            else:
                val = int(rng.integers(r, R + 1))
            log_weight += np.log(R - r + 1) if R > r else 0.0

            if val > 0:
                spectra[i][beta] = val
            l -= val

        for beta in betas:
            fixed_vals[(d_i, beta)].append(spectra[i].get(beta, 0))

    return spectra, log_weight


def _check_jdm_graphical(jdm, nodes_of_class):
    """
    Raise ValueError unless the joint degree matrix is graphical, that is,
    realized by some simple graph (Bassler et al. 2015, Theorem 1).

    jdm has the form returned by _compute_jdm: for a != b, jdm[(a, b)] is
    the number of edges between degree classes a and b, and jdm[(a, a)] is
    twice the number of edges within class a. nodes_of_class[a] lists the
    n_a nodes of degree a. The conditions checked are:
      - jdm[(a, a)] is even for every class a;
      - for every class a, the entries jdm[(a, b)] add up to a * n_a, the
        number of stubs of the nodes of degree a (Theorem 1, condition 1,
        with the class sizes n_a taken from the degrees);
      - at most n_a (n_a - 1) / 2 edges within class a (condition 2);
      - at most n_a n_b edges between classes a and b, a != b (condition 3).
    """
    for (a, b), c in sorted(jdm.items()):
        if a == b and c % 2 != 0:
            raise ValueError(
                f"The joint degree matrix is not graphical: the entry ({a}, {a}) is "
                f"{c}, but it counts each edge between two nodes of degree {a} twice "
                "and must therefore be even."
            )

    row_sum = {}
    for (a, b), c in jdm.items():
        row_sum[a] = row_sum.get(a, 0) + c
    for a in sorted(set(row_sum) | set(nodes_of_class)):
        n_a = len(nodes_of_class.get(a, ()))
        if row_sum.get(a, 0) != a * n_a:
            raise ValueError(
                f"The joint degree matrix does not match the degrees: its entries "
                f"for degree class {a} add up to {row_sum.get(a, 0)}, but the "
                f"{n_a} node(s) of degree {a} have {a * n_a} stub(s)."
            )

    for (a, b), c in sorted(jdm.items()):
        if a > b:
            continue
        n_a = len(nodes_of_class.get(a, ()))
        n_b = len(nodes_of_class.get(b, ()))
        if a == b:
            if c // 2 > n_a * (n_a - 1) // 2:
                raise ValueError(
                    f"The joint degree matrix is not graphical: it requires {c // 2} "
                    f"edge(s) among the {n_a} node(s) of degree {a}, but a simple "
                    f"graph allows at most {n_a * (n_a - 1) // 2}."
                )
        elif c > n_a * n_b:
            raise ValueError(
                f"The joint degree matrix is not graphical: it requires {c} edge(s) "
                f"between the {n_a} node(s) of degree {a} and the {n_b} node(s) of "
                f"degree {b}, but a simple graph allows at most {n_a * n_b}."
            )


def randomize_d2_exact(N, edges, degrees, rng):
    """
    Draw a simple graph with the joint degree matrix (JDM) of the input by
    the algorithm of Bassler et al. (2015).

    The output has exactly the JDM (and therefore the degrees) of the input,
    but in general it is not a uniform sample of the graphs with this JDM:
    different graphs can be drawn with different probabilities. log_weight
    is the logarithm of the importance-sampling weight of the output;
    averages weighted by exp(log_weight) estimate averages over the uniform
    distribution. By default, randomize(edges, d=2) applies JDM-preserving
    edge swaps to this output.

    degrees must be the degrees of edges. ValueError is raised if degrees
    does not have length N or has a negative entry, or if the JDM is not
    graphical (no simple graph realizes it) or does not match degrees.
    edges may contain self-loops or multi-edges as long as the JDM is
    graphical; the JDM counts every copy of a multi-edge, and a self-loop
    counts like an edge between two nodes of the same degree. The output is
    a simple graph.

    Reference:
        K. E. Bassler, C. I. Del Genio, P. L. Erdős, I. Miklós, Z. Toroczkai,
        "Exact sampling of graphs with prescribed degree correlations",
        New J. Phys. 17, 083052 (2015)

    Algorithm:
        1. Draw a degree-spectra matrix, which fixes for each node the
           number of edges to each degree class.
        2. Build each subgraph G_{alpha,beta} independently:
           - alpha == beta (within a degree class): randomize_d1_exact
           - alpha != beta (between two classes): a bipartite version of
             the same sampler (Kim et al. 2012)
        3. Return the union of the subgraphs.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
    degrees : ndarray (N,)
        Degree of each node in edges (a self-loop adds 2).
    rng : numpy.random.Generator
        Only rng.integers is used.

    Returns
    -------
    edges_out : ndarray (M, 2)
        An edge within a degree class is (smaller index, larger index); an
        edge between classes alpha < beta is (node of degree alpha, node of
        degree beta).
    log_weight : float
        Logarithm of the sample weight: the log weight of the degree spectra
        plus the log weights of all subgraphs.

    Raises
    ------
    ValueError
        If degrees does not have length N or has a negative entry, or if the
        JDM is not graphical or does not match degrees.
    """
    if len(degrees) != N:
        raise ValueError(
            f"degrees must have length N = {N}; got length {len(degrees)}"
        )
    if np.any(np.asarray(degrees) < 0):
        raise ValueError(
            f"degrees must be non-negative; got {int(np.min(degrees))}"
        )
    jdm = _compute_jdm(N, edges, degrees)

    # Degree classes
    degree_classes = sorted(set(int(d) for d in degrees if d > 0))
    nodes_of_class = {k: [] for k in degree_classes}
    for v in range(N):
        k = int(degrees[v])
        if k > 0:
            nodes_of_class[k].append(v)

    # Check that the JDM is graphical (Theorem 1).
    _check_jdm_graphical(jdm, nodes_of_class)

    # Step 1: draw the degree spectra.
    spectra, log_w_spectra = _sample_degree_spectra(
        degrees, jdm, nodes_of_class, rng
    )
    log_weight = log_w_spectra

    # Step 2: build each subgraph G_{alpha,beta}.
    result_edges = []

    for alpha in degree_classes:
        for beta in degree_classes:
            if beta < alpha:
                continue

            if alpha == beta:
                e_ab = jdm.get((alpha, alpha), 0) // 2
            else:
                e_ab = jdm.get((alpha, beta), 0)

            if e_ab == 0:
                continue

            nodes_a = np.array(nodes_of_class[alpha], dtype=np.int64)
            nodes_b = np.array(nodes_of_class[beta], dtype=np.int64)

            # Degree of each node of class alpha in this subgraph, from the spectra
            deg_a = np.array([spectra[v].get(beta, 0) for v in nodes_a], dtype=np.int64)

            if alpha == beta:
                # Within a class: randomize_d1_exact on the nodes of the class
                sub_N = len(nodes_a)
                sub_edges, log_w_sub = randomize_d1_exact(
                    sub_N, np.empty((0, 2), dtype=np.int64), deg_a, rng
                )
                # Map local indices to node IDs.
                for u_local, v_local in sub_edges:
                    result_edges.append([nodes_a[u_local], nodes_a[v_local]])
            else:
                # Between two classes: bipartite sampler
                deg_b = np.array([spectra[v].get(alpha, 0) for v in nodes_b], dtype=np.int64)
                sub_edges, log_w_sub = _randomize_bipartite_exact(
                    nodes_a, nodes_b, deg_a, deg_b, rng
                )
                result_edges.extend(sub_edges)

            log_weight += log_w_sub

    edges_out = (
        np.array(result_edges, dtype=np.int64)
        if result_edges
        else np.empty((0, 2), dtype=np.int64)
    )
    return edges_out, log_weight


# -----------------------------------------------------------------------
# Information on a randomization run
# -----------------------------------------------------------------------

# Names of the status codes of the Numba kernels. In info, stop_reason
# reports "max_draws" as "max_attempts"; the name itself is passed to
# randomize() as info["_status"], and randomize() issues a warning for
# "no_rewirable_pair" and "max_draws".
_STATUS_NAMES = {
    STATUS_MAX_ATTEMPTS: "max_attempts",
    STATUS_TOLERANCE: "tolerance",
    STATUS_NO_PAIR: "no_rewirable_pair",
    STATUS_MAX_DRAWS: "max_draws",
}

# Acceptance rules of the rewiring, by the name used in randomize()
_METHOD_CODES = {
    "greedy": METHOD_GREEDY,
    "strict": METHOD_STRICT,
    "annealing": METHOD_ANNEALING,
}


def _empty_info():
    """
    Return an info dict with the six keys reported by
    randomize(..., return_info=True), all set to None.
    """
    return dict(initial_distance=None, final_distance=None, stop_reason=None,
                n_attempts=None, n_accepted=None, log_weight=None)


def _stop_reason(status_name):
    """Return the stop_reason reported in info for a status name."""
    return "max_attempts" if status_name == "max_draws" else status_name


def _count(coeff, M):
    """
    Return the number of attempts floor(coeff * M).

    An integer coeff (int or np.integer) gives the exact product. A float
    coeff is taken as the shortest decimal that represents it in its own
    precision (repr for a Python float, numpy.format_float_positional for a
    NumPy floating-point value), so that the result does not depend on the
    rounding of the floating-point product: _count(0.29, 100) is 29,
    whereas 0.29 * 100 evaluates to 28.999999999999996.
    """
    if isinstance(coeff, (int, np.integer)):
        return int(coeff) * int(M)
    if isinstance(coeff, np.floating):
        text = np.format_float_positional(coeff, unique=True, trim="-")
    else:
        text = repr(float(coeff))
    return math.floor(Fraction(text) * int(M))


# Largest supported number of attempts: the cap on pair draws,
# DRAW_CAP_FACTOR times the planned number of attempts (plus T0_PROPOSALS
# for 'annealing'), must fit in a 64-bit integer.
_MAX_COUNT = (2**63 - 1) // DRAW_CAP_FACTOR - T0_PROPOSALS


def _distance(dist, norm):
    """
    Return D = dist / norm, the distance between the clustering statistic of
    a graph, c(k) or the average clustering coefficient, and its target (see
    _rewire). If norm == 0 (the target has no triangles), D is 0.0 when
    dist == 0 and inf otherwise.
    """
    if norm > 0:
        return float(dist / norm)
    return 0.0 if dist == 0 else float("inf")


# -----------------------------------------------------------------------
# d = 1 and d = 2, simple graphs: exact sampler followed by swaps
# -----------------------------------------------------------------------

def _mix(N, edges, degrees, rng, sample, log_weight, mixing_coeff, jdm, verbose):
    """
    Apply floor(mixing_coeff * M) swap attempts to sample, the output of an
    exact sampler, and return (edges_out, info); M = len(edges).

    jdm=0 selects degree-preserving swaps and jdm=1 swaps that also preserve
    the joint degree matrix (mixing_loop). If the number of attempts is 0,
    sample is returned as it is, no random number is drawn from rng, and
    info['log_weight'] is log_weight. Otherwise one seed is drawn from rng
    for mixing_loop, and info['log_weight'] is None. The cap on pair draws
    is DRAW_CAP_FACTOR times the number of attempts. If verbose, one line
    with the numbers of attempts and accepted swaps and the stop reason is
    printed, also when the number of attempts is 0.
    """
    n_trials = _count(mixing_coeff, len(edges))
    info = _empty_info()
    if n_trials == 0:
        out = sample
        info.update(stop_reason="max_attempts", n_attempts=0, n_accepted=0,
                    log_weight=float(log_weight))
        info["_status"] = "max_attempts"
    else:
        seed = int(rng.integers(0, 2**31))
        out, n_att, n_acc, status = mixing_loop(
            N, np.ascontiguousarray(sample, dtype=np.int64),
            np.ascontiguousarray(degrees, dtype=np.int64),
            seed, n_trials, jdm, DRAW_CAP_FACTOR * n_trials
        )
        name = _STATUS_NAMES[int(status)]
        info.update(stop_reason=_stop_reason(name), n_attempts=int(n_att),
                    n_accepted=int(n_acc))
        info["_status"] = name
    if verbose:
        print(f"Mixing: {info['n_attempts']} swap attempts, "
              f"{info['n_accepted']} accepted ({info['stop_reason']})")
    return out, info


def randomize_d1_mixed(N, edges, degrees, rng, mixing_coeff=100, verbose=False):
    """
    d = 1, simple graphs: a graph drawn by randomize_d1_exact and randomized
    further by degree-preserving swaps.

    The exact sampler draws a simple graph with the given degrees, and
    floor(mixing_coeff * M) swap attempts are then applied to it, where
    M = len(edges). Each attempt takes two edges (u1, v1) and (u2, v2) with
    four distinct end nodes and replaces them by (u1, v2) and (u2, v1) or by
    (u1, u2) and (v1, v2), with probability 1/2 each. A swap that would
    create a multi-edge is rejected but counts as an attempt; pairs of edges
    that share an end node are drawn again and do not count. The uniform
    distribution over the simple graphs with the given degrees is stationary
    under these swaps, so the swaps bring the output close to a uniform
    sample. The swaps run in mixing_loop (Numba).

    Random numbers are drawn from rng in this order: those of
    randomize_d1_exact, then one seed for mixing_loop if the number of
    attempts is positive.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
        Input graph. Only its number of rows M is used.
    degrees : ndarray (N,)
        Degree of each node; the degree sequence must be graphical.
    rng : numpy.random.Generator
    mixing_coeff : int or float
        Non-negative; the number of attempts is floor(mixing_coeff * M).
    verbose : bool
        If True, print the numbers of attempts and accepted swaps, also
        when the number of attempts is 0.

    Returns
    -------
    edges_out : ndarray (M, 2)
        A simple graph with the given degrees.
    info : dict
        The six keys of randomize(..., return_info=True) and '_status'.
        stop_reason, n_attempts and n_accepted describe the swaps;
        initial_distance and final_distance are None. If the number of
        attempts is 0, edges_out is the output of randomize_d1_exact and
        log_weight is its log importance weight; otherwise log_weight is
        None. '_status' is the name of the status of the swaps:
        'max_attempts', 'no_rewirable_pair' (no pair of edges can be
        swapped) or 'max_draws' (the cap on pair draws was reached).
        stop_reason is the same name, except that 'max_draws' is reported as
        'max_attempts'.
    """
    sample, log_weight = randomize_d1_exact(N, edges, degrees, rng)
    return _mix(N, edges, degrees, rng, sample, log_weight, mixing_coeff, 0, verbose)


def randomize_d2_mixed(N, edges, degrees, rng, mixing_coeff=100, verbose=False):
    """
    d = 2, simple graphs: a graph drawn by randomize_d2_exact and randomized
    further by swaps that preserve the joint degree matrix (JDM).

    The exact sampler draws a simple graph with the JDM of edges, and
    floor(mixing_coeff * M) swap attempts are then applied to it, where
    M = len(edges). Each attempt takes two edges (u1, v1) and (u2, v2) with
    four distinct end nodes for which at least one of the two replacements
    preserves the JDM: (u1, v2) and (u2, v1) preserve it if
    deg(u1) == deg(u2) or deg(v1) == deg(v2), and (u1, u2) and (v1, v2)
    preserve it if deg(u1) == deg(v2) or deg(v1) == deg(u2). If both
    replacements preserve the JDM, each is chosen with probability 1/2. A
    swap that would create a multi-edge is rejected but counts as an
    attempt; pairs of edges that cannot be swapped are drawn again and do
    not count. The uniform distribution over the simple graphs with this
    JDM is stationary under these swaps, so the swaps bring the output close
    to a uniform sample. The swaps run in mixing_loop (Numba).

    Random numbers are drawn from rng in this order: those of
    randomize_d2_exact, then one seed for mixing_loop if the number of
    attempts is positive.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
        Input graph, which gives the JDM.
    degrees : ndarray (N,)
        Degree of each node in edges; the JDM must be graphical.
    rng : numpy.random.Generator
    mixing_coeff : int or float
        Non-negative; the number of attempts is floor(mixing_coeff * M).
    verbose : bool
        If True, print the numbers of attempts and accepted swaps, also
        when the number of attempts is 0.

    Returns
    -------
    edges_out : ndarray (M, 2)
        A simple graph with the JDM of edges.
    info : dict
        As in randomize_d1_mixed, with randomize_d2_exact in place of
        randomize_d1_exact.
    """
    sample, log_weight = randomize_d2_exact(N, edges, degrees, rng)
    return _mix(N, edges, degrees, rng, sample, log_weight, mixing_coeff, 1, verbose)


# -----------------------------------------------------------------------
# d = 1.5, 2.1 and 2.5: rewiring toward the clustering of the input
# -----------------------------------------------------------------------

def _rewire(N, edges, degrees, start, rng, rewiring_coeff, method, tol, mixing_coeff,
            jdm, avg_cc, label, mix_status, verbose):
    """
    Rewire start so that its degree-dependent clustering coefficient c(k)
    (avg_cc=0) or its average clustering coefficient (avg_cc=1) approaches
    that of edges, and return (edges_out, info).

    The swaps preserve the degrees (jdm=0, rewiring_loop_d15) or the joint
    degree matrix (jdm=1: rewiring_loop_d25, or rewiring_loop_d21 with
    avg_cc=1) and keep the graph simple. Let tri[k] and tri_tgt[k] be the
    numbers of triangles summed over the nodes of degree k in the current
    graph and in edges (triangles_per_class), and N_k the number of nodes of
    degree k. The distance to the target is D = dist / norm, where the sums
    run over k >= 2 in increasing k.

    With avg_cc=0 (d = 1.5 and 2.5),

        dist = sum over k of coeff[k] * |tri_tgt[k] - tri[k]|,
        norm = sum over k of coeff[k] * tri_tgt[k],

    with coeff[k] = 2 / (k (k - 1)) / N_k for k >= 2 with N_k > 0 (0
    otherwise). Since c(k) = coeff[k] * tri[k],
    D = sum_k |c(k) - c_in(k)| / sum_k c_in(k) with c_in(k) the c(k) of
    edges. compare(edges, edges_out)['ddcc_l1'] evaluates the same
    expression, so it equals D of the output.

    With avg_cc=1 (d = 2.1),

        dist = |sum over k of coeff[k] * (tri_tgt[k] - tri[k])|,
        norm = sum over k of coeff[k] * tri_tgt[k],

    with coeff[k] = 2 / (k (k - 1)) for k >= 2 with N_k > 0 (0 otherwise).
    The average clustering coefficient of a graph with N nodes is
    c_avg = (1/N) sum_k coeff[k] * tri[k], so
    D = |c_avg - c_avg_in| / c_avg_in with c_avg_in the c_avg of edges.
    compare(edges, edges_out)['avg_cc_l1'] evaluates the same expression, so
    it equals D of the output.

    In both cases, if norm == 0, D is 0.0 when dist == 0 and inf otherwise.

    The rewiring makes at most R = floor(rewiring_coeff * M) attempts, with
    M = len(edges), and accepts swaps by the rule given by method. tol and
    floor(mixing_coeff * M), the number of attempts inside the tolerance
    band, determine when it stops before R attempts (see rewiring_loop in
    _numba_core). One seed is drawn from rng for the kernel, also when
    R = 0. The cap on pair draws is DRAW_CAP_FACTOR * max(R + T0_PROPOSALS, 1)
    for 'annealing', which makes T0_PROPOSALS proposals to estimate its
    initial temperature, and DRAW_CAP_FACTOR * max(R, 1) for the other
    methods.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
        Input graph, which gives the target c(k) or average clustering
        coefficient.
    degrees : ndarray (N,)
        Degree of each node, the same in edges and in start.
    start : ndarray (M, 2)
        Simple graph at which the rewiring starts.
    rng : numpy.random.Generator
    rewiring_coeff, method, tol, mixing_coeff
        As in randomize(); method is 'greedy', 'strict' or 'annealing', and
        tol is None or a non-negative number.
    jdm : int
        0 for d = 1.5, and 1 for d = 2.1 and 2.5.
    avg_cc : int
        0 for d = 1.5 and 2.5 (target c(k)), and 1 for d = 2.1 (target the
        average clustering coefficient). avg_cc=1 is used with jdm=1 only:
        it selects rewiring_loop_d21, whose swaps preserve the joint degree
        matrix.
    label : str
        Name of the model in the printed messages, e.g. "d=1.5".
    mix_status : str
        '_status' of the mixing that produced start.
    verbose : bool
        If True, print the planned number of attempts before the rewiring
        and its result after it.

    Returns
    -------
    edges_out : ndarray (M, 2)
    info : dict
        The six keys of randomize(..., return_info=True) and '_status'.
        initial_distance and final_distance are D of start and of edges_out.
        stop_reason, n_attempts and n_accepted describe the rewiring; the
        mixing that produced start is not counted. log_weight is None.
        stop_reason is the name of the status of the rewiring
        ('max_attempts', 'tolerance' or 'no_rewirable_pair'), with
        'max_draws' reported as 'max_attempts'. '_status' is
        'no_rewirable_pair' if the mixing or the rewiring found no pair of
        edges that can be swapped, otherwise 'max_draws' if either of them
        reached its cap on pair draws, and otherwise the name of the status
        of the rewiring.
    """
    M = len(edges)
    node_degree = np.ascontiguousarray(degrees, dtype=np.int64)
    max_k = int(node_degree.max())
    k_size = max_k + 1
    N_k = np.bincount(node_degree, minlength=k_size)
    coeff = np.zeros(k_size, dtype=np.float64)
    for k in range(2, k_size):
        if N_k[k] > 0:
            if avg_cc:
                coeff[k] = 2.0 / (k * (k - 1))
            else:
                coeff[k] = 2.0 / (k * (k - 1)) / N_k[k]

    # Target: triangles per degree class of the input graph
    tri_tgt = triangles_per_class(N, np.ascontiguousarray(edges, dtype=np.int64),
                                  node_degree, k_size)

    R = _count(rewiring_coeff, M)
    n_mix = _count(mixing_coeff, M)
    method_code = _METHOD_CODES[method]
    tol_val = -1.0 if tol is None else float(tol)
    planned = R + (T0_PROPOSALS if method_code == METHOD_ANNEALING else 0)
    max_draws = DRAW_CAP_FACTOR * max(planned, 1)

    seed = int(rng.integers(0, 2**31))

    if verbose:
        print(f"Rewiring ({label}, method={method}): up to {R} attempts")
    if avg_cc:
        loop = rewiring_loop_d21
    else:
        loop = rewiring_loop_d25 if jdm else rewiring_loop_d15
    out, dist0, dist1, norm, n_att, n_acc, status = loop(
        N, np.ascontiguousarray(start, dtype=np.int64), node_degree, tri_tgt, coeff,
        k_size, seed, R, n_mix, method_code, tol_val, max_draws
    )

    name = _STATUS_NAMES[int(status)]
    info = _empty_info()
    info.update(initial_distance=_distance(dist0, norm),
                final_distance=_distance(dist1, norm),
                stop_reason=_stop_reason(name),
                n_attempts=int(n_att), n_accepted=int(n_acc))
    if "no_rewirable_pair" in (mix_status, name):
        info["_status"] = "no_rewirable_pair"
    elif "max_draws" in (mix_status, name):
        info["_status"] = "max_draws"
    else:
        info["_status"] = name

    if verbose:
        print(f"Rewiring stopped ({info['stop_reason']}) after {info['n_attempts']} "
              f"attempts, {info['n_accepted']} accepted; "
              f"D = {info['final_distance']:.6f} "
              f"(initial {info['initial_distance']:.6f})")
    return out, info


# -----------------------------------------------------------------------
# d = 1.5: degree sequence and degree-dependent clustering coefficient c(k)
# -----------------------------------------------------------------------

def randomize_d15(N, edges, degrees, rng, rewiring_coeff=500, *, method="annealing",
                  tol=None, mixing_coeff=100, verbose=False):
    """
    d = 1.5: randomization that preserves the degree sequence and moves the
    degree-dependent clustering coefficient c(k) toward that of the input.

    The random c(k) model of Colomer-de-Simón et al. (2013) constrains the
    degree sequence and c(k). This function preserves the degree sequence
    exactly and moves c(k) toward that of the input by rewiring, which need
    not reach it. It does not constrain the joint degree matrix, and the
    rewiring toward c(k) can change the degree correlations.

    Steps:
      1. randomize_d1_mixed draws the starting graph: a simple graph with the
         degrees of the input, drawn by randomize_d1_exact and randomized
         further by floor(mixing_coeff * M) degree-preserving swaps.
      2. _rewire applies at most floor(rewiring_coeff * M) degree-preserving
         swap attempts that keep the graph simple, accepting swaps by the
         rule given by method, so that c(k) approaches that of the input
         (rewiring_loop_d15, Numba).

    The output is a simple graph with the degrees of the input. Its c(k)
    need not equal that of the input, and the output is not guaranteed to
    be a uniform sample of the graphs with these degrees and this c(k).

    Random numbers are drawn from rng in this order: those of
    randomize_d1_exact, one seed for the swaps of step 1 if
    floor(mixing_coeff * M) > 0, and one seed for the rewiring. From the same
    state of rng, the starting graph is therefore the output of
    randomize_d1_mixed.

    Reference:
        P. Colomer-de-Simón, M. Á. Serrano, M. G. Beiró,
        J. I. Alvarez-Hamelin, M. Boguñá, "Deciphering the global
        organization of clustering in real complex networks",
        Sci. Rep. 3, 2517 (2013), doi:10.1038/srep02517

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
        Input graph; must be simple.
    degrees : ndarray (N,)
        Degree of each node in edges.
    rng : numpy.random.Generator
    rewiring_coeff, method, tol, mixing_coeff, verbose
        As in randomize().

    Returns
    -------
    edges_out : ndarray (M, 2)
    info : dict
        As returned by _rewire: the six keys of randomize(...,
        return_info=True) and '_status'.
    """
    start, mix_info = randomize_d1_mixed(N, edges, degrees, rng, mixing_coeff=mixing_coeff,
                                         verbose=verbose)
    return _rewire(N, edges, degrees, start, rng, rewiring_coeff, method, tol, mixing_coeff,
                   jdm=0, avg_cc=0, label="d=1.5", mix_status=mix_info["_status"],
                   verbose=verbose)


# -----------------------------------------------------------------------
# d = 2, simple=False: stub matching by joint degree matrix (multigraph)
# -----------------------------------------------------------------------

def randomize_d2(N, edges, degrees, rng):
    """
    d = 2, multigraph version: stub matching that preserves the joint degree
    matrix (JDM).

    Node v gets degrees[v] stubs, and the stubs of each degree class are
    shuffled uniformly. The degree classes k, and for each k the classes l
    with jdm[(k, l)] > 0, are then processed in random order: the edges
    between classes k and l (or within class k when l == k) are formed by
    taking stubs from the ends of the shuffled lists. The JDM, with every
    copy of a multi-edge counted, is preserved, and the output may contain
    self-loops and multi-edges.

    Returns
    -------
    edges_out : ndarray (M, 2)
    """
    jdm = _compute_jdm(N, edges, degrees)
    # jdm counts each edge in both directions (see _compute_jdm).

    # Stubs of each degree class, shuffled
    stub_lists = {}
    for v in range(N):
        k = int(degrees[v])
        if k not in stub_lists:
            stub_lists[k] = []
        for _ in range(k):
            stub_lists[k].append(v)

    for k in stub_lists:
        arr = np.array(stub_lists[k], dtype=np.int64)
        rng.shuffle(arr)
        stub_lists[k] = list(arr)

    # Process the classes k in random order. The classes are sorted before
    # shuffling, so that for a given input the order depends only on the seed.
    ks = np.array(sorted(set(k for k, l in jdm.keys())), dtype=np.int64)
    rng.shuffle(ks)

    result_edges = []
    jdm_work = dict(jdm)

    for k in ks.tolist():
        # Partner classes l of class k, in random order
        ls = np.array(sorted(set(l for (kk, l) in jdm_work.keys() if kk == k)), dtype=np.int64)
        rng.shuffle(ls)
        for l in ls.tolist():
            while jdm_work.get((k, l), 0) > 0:
                u = stub_lists[k].pop()
                v = stub_lists[l].pop()
                result_edges.append((u, v))
                jdm_work[(k, l)] -= 1
                jdm_work[(l, k)] -= 1

    return np.array(result_edges, dtype=np.int64)


# -----------------------------------------------------------------------
# d = 2.1: joint degree matrix and average clustering coefficient
# -----------------------------------------------------------------------

def randomize_d21(N, edges, degrees, rng, rewiring_coeff=500, *, method="annealing",
                  tol=None, mixing_coeff=100, verbose=False):
    """
    d = 2.1: randomization that preserves the joint degree matrix (JDM) and
    moves the average clustering coefficient toward that of the input.

    The average clustering coefficient of a graph with N nodes is
    c_avg = (1/N) sum_v c_v, where c_v = 2 t_v / (k_v (k_v - 1)) is the
    local clustering coefficient of node v, k_v is its degree and t_v the
    number of triangles that contain it, and c_v = 0 if k_v < 2 (the value
    of networkx.average_clustering with the default count_zeros=True).

    The 2.1K-random graphs of Orsini et al. (2015) are defined as the
    2K-random graphs (d = 2) with a given average clustering coefficient.
    This function preserves the JDM exactly and moves c_avg toward that of
    the input by rewiring, which need not reach it. It is randomize_d25
    with c_avg in place of the degree-dependent clustering coefficient c(k)
    as the target. Since the degrees are fixed,
    c_avg = (1/N) sum_k N_k c(k), where N_k is the number of nodes of degree
    k, so a graph with the JDM and the c(k) of the input also has its c_avg:
    the constraints of d = 2, 2.1 and 2.5 are nested. The output of d = 2.1
    is not constrained to have the c(k) of the input.

    Steps:
      1. randomize_d2_mixed draws the starting graph: a simple graph with the
         JDM of the input, drawn by randomize_d2_exact and randomized further
         by floor(mixing_coeff * M) JDM-preserving swaps.
      2. _rewire applies at most floor(rewiring_coeff * M) JDM-preserving
         swap attempts that keep the graph simple, accepting swaps by the
         rule given by method, so that c_avg approaches that of the input
         (rewiring_loop_d21, Numba).

    The output is a simple graph with the JDM (and hence the degrees) of the
    input. Its c_avg need not equal that of the input, and the output is not
    guaranteed to be a uniform sample of the graphs with this JDM and this
    c_avg.

    Random numbers are drawn from rng in this order: those of
    randomize_d2_exact, one seed for the swaps of step 1 if
    floor(mixing_coeff * M) > 0, and one seed for the rewiring. These are
    the draws of randomize_d25, so from the same state of rng and with the
    same mixing_coeff, d = 2.1 and d = 2.5 start the rewiring from the same
    graph, the output of randomize_d2_mixed.

    Reference:
        C. Orsini, M. Dankulov, P. Colomer-de-Simón et al., "Quantifying
        randomness in real networks", Nat. Commun. 6, 8627 (2015),
        doi:10.1038/ncomms9627

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
        Input graph; must be simple.
    degrees : ndarray (N,)
        Degree of each node in edges.
    rng : numpy.random.Generator
    rewiring_coeff, method, tol, mixing_coeff, verbose
        As in randomize().

    Returns
    -------
    edges_out : ndarray (M, 2)
    info : dict
        As returned by _rewire: the six keys of randomize(...,
        return_info=True) and '_status'.
    """
    start, mix_info = randomize_d2_mixed(N, edges, degrees, rng, mixing_coeff=mixing_coeff,
                                         verbose=verbose)
    return _rewire(N, edges, degrees, start, rng, rewiring_coeff, method, tol, mixing_coeff,
                   jdm=1, avg_cc=1, label="d=2.1", mix_status=mix_info["_status"],
                   verbose=verbose)


# -----------------------------------------------------------------------
# d = 2.5: joint degree matrix and degree-dependent clustering coefficient c(k)
# -----------------------------------------------------------------------

def randomize_d25(N, edges, degrees, rng, rewiring_coeff=500, *, method="annealing",
                  tol=None, mixing_coeff=100, verbose=False):
    """
    d = 2.5: randomization that preserves the joint degree matrix (JDM) and
    moves the degree-dependent clustering coefficient c(k) toward that of
    the input.

    Steps:
      1. randomize_d2_mixed draws the starting graph: a simple graph with the
         JDM of the input, drawn by randomize_d2_exact and randomized further
         by floor(mixing_coeff * M) JDM-preserving swaps.
      2. _rewire applies at most floor(rewiring_coeff * M) JDM-preserving
         swap attempts that keep the graph simple, accepting swaps by the
         rule given by method, so that c(k) approaches that of the input
         (rewiring_loop_d25, Numba).

    The output is a simple graph with the JDM (and hence the degrees) of the
    input. Its c(k) need not equal that of the input, and the output is not
    guaranteed to be a uniform sample of the graphs with this JDM and this
    c(k).

    Random numbers are drawn from rng in this order: those of
    randomize_d2_exact, one seed for the swaps of step 1 if
    floor(mixing_coeff * M) > 0, and one seed for the rewiring. From the same
    state of rng, the starting graph is therefore the output of
    randomize_d2_mixed.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : ndarray (M, 2)
        Input graph; must be simple.
    degrees : ndarray (N,)
        Degree of each node in edges.
    rng : numpy.random.Generator
    rewiring_coeff, method, tol, mixing_coeff, verbose
        As in randomize().

    Returns
    -------
    edges_out : ndarray (M, 2)
    info : dict
        As returned by _rewire: the six keys of randomize(...,
        return_info=True) and '_status'.
    """
    start, mix_info = randomize_d2_mixed(N, edges, degrees, rng, mixing_coeff=mixing_coeff,
                                         verbose=verbose)
    return _rewire(N, edges, degrees, start, rng, rewiring_coeff, method, tol, mixing_coeff,
                   jdm=1, avg_cc=0, label="d=2.5", mix_status=mix_info["_status"],
                   verbose=verbose)
