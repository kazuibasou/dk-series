"""
Numba kernels for the swap-based steps of dk_series.

Graphs are passed as int64 edge arrays of shape (M, 2) with node indices
0..N-1, together with node_degree, the degree of every node. A swap takes two
edges (u1, v1) and (u2, v2) whose four end nodes are distinct and replaces
them by one of two pairs of edges:

    case 0: (u1, v2) and (u2, v1)
    case 1: (u1, u2) and (v1, v2)

Both cases preserve the degree of every node.

Proposals
---------
Two row indices i1 and i2 are drawn independently and uniformly from 0..M-1
(they may coincide), and (u1, v1) = edges[i1], (u2, v2) = edges[i2]. With
jdm=0 every pair with four distinct end nodes can be swapped, and the case is
chosen with probability 1/2 each. With jdm=1 the swap must also preserve the
joint degree matrix (JDM), that is, at least one of

    c0: deg(u1) == deg(u2) or deg(v1) == deg(v2)   (case 0 preserves the JDM)
    c1: deg(u1) == deg(v2) or deg(v1) == deg(u2)   (case 1 preserves the JDM)

must hold. If both hold, each case is chosen with probability 1/2; otherwise
the case that preserves the JDM is used. A pair that cannot be swapped is
redrawn and does not count as an attempt. Every pair that can be swapped
counts as one attempt. A swap that would create a multi-edge is rejected (the
attempt still counts), so a simple input graph stays simple. Every pair draw
counts toward max_draws; a kernel that reaches this cap stops with
STATUS_MAX_DRAWS. Before the first draw, mixing_loop and rewiring_loop check
in O(M) time whether the graph has a pair of edges that can be swapped; if it
has none, they make no attempt and return STATUS_NO_PAIR. mixing_loop makes
this check only when n_trials > 0, and rewiring_loop makes it as step 4 of
the checks at the start listed in its docstring.

Kernels
-------
triangles_per_class
    Number of triangles per degree class.
mixing_loop
    Swaps that preserve the degrees (jdm=0, d = 1) or the JDM (jdm=1, d = 2).
    Every swap that keeps the graph simple is accepted.
rewiring_loop
    Swaps that move the degree-dependent clustering coefficient c(k)
    (avg_cc=0) or the average clustering coefficient (avg_cc=1) toward a
    target, with the acceptance rule METHOD_GREEDY, METHOD_STRICT or
    METHOD_ANNEALING. rewiring_loop_d15 calls it with jdm=0 and avg_cc=0
    (degree-preserving swaps, the JDM is not constrained; target c(k)),
    rewiring_loop_d25 with jdm=1 and avg_cc=0 (JDM-preserving swaps; target
    c(k)), and rewiring_loop_d21 with jdm=1 and avg_cc=1 (JDM-preserving
    swaps; target the average clustering coefficient).

Distance to the target
----------------------
Let tri[k] be the number of triangles summed over the nodes of degree k (a
triangle is counted once at each of its three nodes) and N_k the number of
nodes of degree k. rewiring_loop keeps tri[k] as integers and evaluates a
distance dist and a normalization norm from the integer counts whenever it
needs them; D = dist / norm. The coefficients coeff[k] are passed by the
caller, and every sum below runs over k >= 2 in increasing k.

With avg_cc=0 (target c(k)), coeff[k] = 2 / (k (k - 1)) / N_k for k >= 2
with N_k > 0 (0 otherwise), so that c(k) = coeff[k] * tri[k], and

    dist = sum of coeff[k] * |tri_target[k] - tri[k]|
    norm = sum of coeff[k] * tri_target[k]

D is the normalized L1 distance between c(k) and the target.

With avg_cc=1 (target the average clustering coefficient),
coeff[k] = 2 / (k (k - 1)) for k >= 2 with N_k > 0 (0 otherwise), and

    dist = |sum of coeff[k] * (tri_target[k] - tri[k])|
    norm = sum of coeff[k] * tri_target[k]

The local clustering coefficient of a node v of degree k_v >= 2 is
2 t_v / (k_v (k_v - 1)), where t_v is the number of triangles that contain v,
and it is 0 for k_v < 2. The average clustering coefficient of a graph with N
nodes, c_avg = (1/N) sum_v 2 t_v / (k_v (k_v - 1)), therefore equals
(1/N) sum of coeff[k] * tri[k]. N and the degrees do not change, so D is the
relative difference |c_avg - c_avg_target| / c_avg_target.

The sum for dist skips the classes that contain no node and have
tri_target[k] = 0; their terms are 0, so skipping them does not change the
value.

dist is a floating-point sum, and the acceptance rules of rewiring_loop and
the estimate of the initial temperature compare these floating-point values.
Two graphs whose distances are equal in exact arithmetic (for example, when
two classes have equal coefficients) can get values of dist that differ by a
rounding error; for a swap between such graphs, the rounding decides whether
dist decreases, increases or stays the same.

With avg_cc=1, the terms of the sum for dist can have either sign. A graph
whose c_avg equals the target in exact arithmetic, but with
tri[k] != tri_target[k] for some k, can get a small positive dist instead of
0.0 (a rounding error, typically of the order of 1e-16 times the sum of the
absolute values of the terms), because the terms cancel only up to rounding.
For example, with tri_target[k] - tri[k] = 1, -2 and -2 for k = 2, 3 and 4
(and 0 for the other k), the terms 1 - 2/3 - 1/3 sum to 0, but dist
evaluates to about 5.6e-17. D = 0, and the tolerance tol = 0, are
therefore reached only when dist evaluates to 0.0, as it does when
tri[k] = tri_target[k] for every k. A small positive tol, such as 1e-12,
treats such graphs as reaching the target. dist can also evaluate to 0.0
while tri[k] != tri_target[k] for some k: with the differences 1 and -3
for k = 2 and 3 (and 0 for the other k), 1 - 3 * (1/3) evaluates to 0.0.

Status codes
------------
STATUS_MAX_ATTEMPTS (0)  All planned attempts were made.
STATUS_TOLERANCE (1)     rewiring_loop stopped by its tolerance rule.
STATUS_NO_PAIR (2)       No pair of edges can be swapped; nothing was done.
STATUS_MAX_DRAWS (3)     The number of pair draws reached max_draws.

mixing_loop and rewiring_loop call np.random.seed(seed), which seeds Numba's
internal random number generator, at their start, so their results are
determined by their arguments. The kernels print nothing and do not modify
their input arrays.
"""
import numpy as np
import numba


STATUS_MAX_ATTEMPTS = 0
STATUS_TOLERANCE = 1
STATUS_NO_PAIR = 2
STATUS_MAX_DRAWS = 3
METHOD_GREEDY = 0
METHOD_STRICT = 1
METHOD_ANNEALING = 2
DRAW_CAP_FACTOR = 100      # cap on pair draws = DRAW_CAP_FACTOR x planned attempts
T0_PROPOSALS = 20000       # proposals used to estimate the initial temperature
SA_FRACTION = 0.9          # annealing phase = first floor(SA_FRACTION * R) attempts
SA_COOLING = 1000.0        # temperature goes from T0 to T0 / SA_COOLING


# -----------------------------------------------------------------------
# Adjacency lists: padded 2-D array nlist[N, max_k + 2] and counts ncount[N]
# -----------------------------------------------------------------------

@numba.njit(cache=True)
def _max_degree(node_degree):
    """Return the largest entry of node_degree (0 for an empty array)."""
    max_k = 0
    for v in range(node_degree.shape[0]):
        if node_degree[v] > max_k:
            max_k = node_degree[v]
    return max_k


@numba.njit(cache=True)
def _fill_nlist(nlist, ncount, edges, node_degree):
    """Fill the adjacency lists of the graph given by edges.

    Each edge (u, v) appends v to the list of u and u to the list of v, so a
    multi-edge appears with its multiplicity and a self-loop adds two entries.
    Raises ValueError if a node index is out of range or if the number of
    entries of a node differs from node_degree.
    """
    N = ncount.shape[0]
    width = nlist.shape[1]
    for v in range(N):
        ncount[v] = 0
    for i in range(edges.shape[0]):
        u = edges[i, 0]
        v = edges[i, 1]
        if u < 0 or u >= N or v < 0 or v >= N:
            raise ValueError("edges contains a node index outside 0..N-1")
        if ncount[u] >= width:
            raise ValueError("node_degree does not match the degrees in edges")
        nlist[u, ncount[u]] = v
        ncount[u] += 1
        if ncount[v] >= width:
            raise ValueError("node_degree does not match the degrees in edges")
        nlist[v, ncount[v]] = u
        ncount[v] += 1
    for v in range(N):
        if ncount[v] != node_degree[v]:
            raise ValueError("node_degree does not match the degrees in edges")


@numba.njit(cache=True)
def _build_nlist(N, edges, node_degree):
    """Return (nlist, ncount), the padded adjacency lists of edges."""
    if node_degree.shape[0] != N:
        raise ValueError("node_degree must have length N")
    max_k = _max_degree(node_degree)
    nlist = np.full((N, max_k + 2), -1, dtype=np.int64)
    ncount = np.zeros(N, dtype=np.int64)
    _fill_nlist(nlist, ncount, edges, node_degree)
    return nlist, ncount


@numba.njit(cache=True)
def _count_in_nlist(nlist, ncount, v, target):
    """Return the number of entries equal to target in the list of v."""
    count = 0
    for i in range(ncount[v]):
        if nlist[v, i] == target:
            count += 1
    return count


@numba.njit(cache=True)
def _has_edge(nlist, ncount, a, b):
    """Return True if a and b are adjacent; scans the shorter of the two lists."""
    if ncount[a] <= ncount[b]:
        x = a
        y = b
    else:
        x = b
        y = a
    for i in range(ncount[x]):
        if nlist[x, i] == y:
            return True
    return False


@numba.njit(cache=True)
def _add_edge_nlist(nlist, ncount, v, w):
    """Append the undirected edge (v, w) to the adjacency lists."""
    nlist[v, ncount[v]] = w
    ncount[v] += 1
    nlist[w, ncount[w]] = v
    ncount[w] += 1


@numba.njit(cache=True)
def _remove_edge_nlist(nlist, ncount, v, w):
    """Remove one copy of the undirected edge (v, w) from the adjacency lists.

    The removed entry is overwritten with the last entry of the list.
    """
    for i in range(ncount[v]):
        if nlist[v, i] == w:
            ncount[v] -= 1
            nlist[v, i] = nlist[v, ncount[v]]
            break
    for i in range(ncount[w]):
        if nlist[w, i] == v:
            ncount[w] -= 1
            nlist[w, i] = nlist[w, ncount[w]]
            break


# -----------------------------------------------------------------------
# Triangle counts per degree class
# -----------------------------------------------------------------------

@numba.njit(cache=True)
def _triangles_from_nlist(N, nlist, ncount, node_degree, k_size):
    """Return tri[k] = sum of t_v over the nodes v of degree k.

    t_v sums, over the pairs of entries (u, w) of the list of v with v, u and
    w distinct, the number of entries w in the list of u. In a simple graph,
    t_v is the number of triangles that contain v.
    """
    tri = np.zeros(k_size, dtype=np.int64)
    for v in range(N):
        k = node_degree[v]
        if k < 2:
            continue
        s = 0
        for i in range(ncount[v] - 1):
            u = nlist[v, i]
            for j in range(i + 1, ncount[v]):
                w = nlist[v, j]
                if v != u and v != w and u != w:
                    s += _count_in_nlist(nlist, ncount, u, w)
        tri[k] += s
    return tri


@numba.njit(cache=True)
def triangles_per_class(N, edges, node_degree, k_size):
    """Count the triangles of each degree class.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : int64 ndarray of shape (M, 2)
        Edge list with node indices 0..N-1. A multi-edge is counted with its
        multiplicity, and a self-loop is not part of any triangle.
    node_degree : int64 ndarray of shape (N,)
        Degree of every node in edges (a self-loop adds 2).
    k_size : int
        Length of the output; must be larger than the maximum degree.

    Returns
    -------
    tri : int64 ndarray of shape (k_size,)
        tri[k] is the sum of t_v over the nodes v of degree k. For a node v,
        t_v counts the pairs of neighbor entries (u, w) of v with v, u and w
        distinct, each weighted by the number of edges between u and w; in a
        simple graph, t_v is the number of triangles that contain v. With
        N_k the number of nodes of degree k, the degree-dependent clustering
        coefficient is c(k) = 2 * tri[k] / (k * (k - 1) * N_k) for k >= 2.
        tri[0] and tri[1] are 0.
    """
    nlist, ncount = _build_nlist(N, edges, node_degree)
    if k_size <= _max_degree(node_degree):
        raise ValueError("k_size must be larger than the maximum degree")
    return _triangles_from_nlist(N, nlist, ncount, node_degree, k_size)


@numba.njit(cache=True, inline="always")   # called once per attempt; inlined into its callers
def _dist_mismatch(tri_target, tri_cur, delta, coeff, classes, avg_cc):
    """Return (dist, mismatch) for the triangle counts tri_cur + delta.

    With n_k = tri_cur[k] + delta[k] and the sums over k >= 2 in increasing
    k, mismatch = sum of |tri_target[k] - n_k| and

        dist = sum of coeff[k] * |tri_target[k] - n_k|      (avg_cc=0)
        dist = |sum of coeff[k] * (tri_target[k] - n_k)|    (avg_cc=1)

    The sums run over the entries k >= 2 of classes, which lists in
    increasing order every class whose term can be nonzero; each class left
    out has n_k = tri_target[k] = 0 and would add coeff[k] * 0, so the
    result equals the sum over all k >= 2.
    """
    dist = 0.0
    mismatch = 0
    for j in range(classes.shape[0]):
        k = classes[j]
        if k < 2:
            continue
        diff = tri_target[k] - (tri_cur[k] + delta[k])
        abs_diff = -diff if diff < 0 else diff
        if avg_cc == 0:
            dist += coeff[k] * abs_diff
        else:
            dist += coeff[k] * diff     # signed; the absolute value is taken below
        mismatch += abs_diff
    if avg_cc != 0:
        dist = abs(dist)
    return dist, mismatch


@numba.njit(cache=True)
def _at_target(dist, mismatch, avg_cc):
    """Return True if D = 0: mismatch == 0 (every triangle count equals its
    target) for avg_cc=0, and dist == 0.0 for avg_cc=1, where dist can be 0.0
    while some triangle counts differ from their targets.
    """
    if avg_cc == 0:
        return mismatch == 0
    return dist == 0.0


@numba.njit(cache=True)
def _reached(dist, mismatch, norm, tol):
    """Return True if the tolerance is reached.

    The tolerance is reached when tol >= 0 and either norm > 0 and
    dist / norm <= tol, or norm == 0 and mismatch == 0 (no triangle left).
    """
    return tol >= 0.0 and ((norm > 0.0 and dist / norm <= tol)
                           or (norm == 0.0 and mismatch == 0))


# -----------------------------------------------------------------------
# Change in the triangle counts caused by a swap
# -----------------------------------------------------------------------

@numba.njit(cache=True)
def _calculate_num_tri_to_add(nlist, ncount, node_degree, u1, v1, v2, num_tri_to_add):
    """Add a partial change in the triangle counts per degree class.

    For every neighbor k of u1 (with deg(k) > 1 and k != u1), subtracts the
    triangles (u1, v1, k) that disappear when the edge (u1, v1) is removed and
    adds the triangles (u1, v2, k) that appear when the edge (u1, v2) is
    added, each at the classes of its three nodes. _delta_case0 and
    _delta_case1 combine two such terms with the corrections for the
    triangles that involve both swapped edges.
    """
    for i in range(ncount[u1]):
        k = nlist[u1, i]
        if node_degree[k] <= 1 or u1 == k:
            continue

        if v1 != k and node_degree[v1] > 1:
            t_minus = _count_in_nlist(nlist, ncount, v1, k)
            num_tri_to_add[node_degree[u1]] -= t_minus
            num_tri_to_add[node_degree[v1]] -= t_minus
            num_tri_to_add[node_degree[k]] -= t_minus

        if v2 != k and node_degree[v2] > 1:
            t_plus = _count_in_nlist(nlist, ncount, v2, k)
            num_tri_to_add[node_degree[u1]] += t_plus
            num_tri_to_add[node_degree[k]] += t_plus
            num_tri_to_add[node_degree[v2]] += t_plus


@numba.njit(cache=True)
def _delta_case0(nlist, ncount, node_degree, u1, v1, u2, v2, num_tri_to_add):
    """Add the change in the triangle counts per degree class caused by the
    case 0 swap (u1, v1), (u2, v2) -> (u1, v2), (u2, v1).

    The adjacency lists describe the graph before the swap.
    """
    _calculate_num_tri_to_add(nlist, ncount, node_degree, u1, v1, v2, num_tri_to_add)
    _calculate_num_tri_to_add(nlist, ncount, node_degree, u2, v2, v1, num_tri_to_add)
    if node_degree[v1] > 1 and node_degree[v2] > 1:
        t = _count_in_nlist(nlist, ncount, v1, v2)
        num_tri_to_add[node_degree[u1]] -= t
        num_tri_to_add[node_degree[v1]] -= 2 * t
        num_tri_to_add[node_degree[u2]] -= t
        num_tri_to_add[node_degree[v2]] -= 2 * t
    if node_degree[u1] > 1 and node_degree[u2] > 1:
        t = _count_in_nlist(nlist, ncount, u2, u1)
        if node_degree[v1] > 1:
            num_tri_to_add[node_degree[u1]] -= t
            num_tri_to_add[node_degree[u2]] -= t
            num_tri_to_add[node_degree[v1]] -= t
        if node_degree[v2] > 1:
            num_tri_to_add[node_degree[u1]] -= t
            num_tri_to_add[node_degree[u2]] -= t
            num_tri_to_add[node_degree[v2]] -= t


@numba.njit(cache=True)
def _delta_case1(nlist, ncount, node_degree, u1, v1, u2, v2, num_tri_to_add):
    """Add the change in the triangle counts per degree class caused by the
    case 1 swap (u1, v1), (u2, v2) -> (u1, u2), (v1, v2).

    The adjacency lists describe the graph before the swap.
    """
    _calculate_num_tri_to_add(nlist, ncount, node_degree, u1, v1, u2, num_tri_to_add)
    _calculate_num_tri_to_add(nlist, ncount, node_degree, v2, u2, v1, num_tri_to_add)
    if node_degree[v1] > 1 and node_degree[u2] > 1:
        t = _count_in_nlist(nlist, ncount, v1, u2)
        num_tri_to_add[node_degree[u1]] -= t
        num_tri_to_add[node_degree[v1]] -= 2 * t
        num_tri_to_add[node_degree[u2]] -= 2 * t
        num_tri_to_add[node_degree[v2]] -= t
    if node_degree[u1] > 1 and node_degree[v2] > 1:
        t = _count_in_nlist(nlist, ncount, v2, u1)
        if node_degree[v1] > 1:
            num_tri_to_add[node_degree[u1]] -= t
            num_tri_to_add[node_degree[v2]] -= t
            num_tri_to_add[node_degree[v1]] -= t
        if node_degree[u2] > 1:
            num_tri_to_add[node_degree[u1]] -= t
            num_tri_to_add[node_degree[v2]] -= t
            num_tri_to_add[node_degree[u2]] -= t


# -----------------------------------------------------------------------
# Existence of a pair of edges that can be swapped
# -----------------------------------------------------------------------

@numba.njit(cache=True)
def _family_has_disjoint_pair(us, vs, n):
    """Return True if the edges (us[t], vs[t]), t < n, include two edges
    without a common end node.

    The edges must not be self-loops. Runs in O(n) time, using the fact that a
    family of edges in which every two edges meet is a star (possibly with
    multi-edges) or a triangle.
    """
    if n < 2:
        return False
    a = us[0]
    b = vs[0]
    xa = -1     # other end node of the edges that meet the first edge only at a
    xb = -1     # same for b; -2 means at least two different end nodes
    for t in range(1, n):
        c = us[t]
        d = vs[t]
        ha = (c == a) or (d == a)
        hb = (c == b) or (d == b)
        if (not ha) and (not hb):
            return True
        if ha and hb:
            continue
        if ha:
            x = d if c == a else c
            if xa == -1:
                xa = x
            elif xa != x:
                xa = -2
        else:
            y = d if c == b else c
            if xb == -1:
                xb = y
            elif xb != y:
                xb = -2
    if xa == -1 or xb == -1:
        return False
    if xa == -2 or xb == -2:
        return True
    return xa != xb


@numba.njit(cache=True)
def _has_rewirable_pair(edges, node_degree, k_size, jdm):
    """Return True if the graph has a pair of edges that can be swapped.

    jdm=0: two edges with four distinct end nodes. jdm=1: in addition, an end
    node of one edge has the same degree as an end node of the other (c0 or
    c1 in the module docstring). Runs in O(M + k_size) time. After a swap,
    the two new edges form a pair that can be swapped (the reverse swap), so
    the answer does not change during a run.
    """
    M = edges.shape[0]
    if jdm == 0:
        us = np.empty(M, np.int64)
        vs = np.empty(M, np.int64)
        n = 0
        for i in range(M):
            if edges[i, 0] != edges[i, 1]:
                us[n] = edges[i, 0]
                vs[n] = edges[i, 1]
                n += 1
        return _family_has_disjoint_pair(us, vs, n)
    # Family k: the edges with an end node of degree k. A pair of edges can
    # be swapped if and only if some family contains two disjoint edges.
    cnt = np.zeros(k_size, np.int64)
    for i in range(M):
        u = edges[i, 0]
        v = edges[i, 1]
        if u == v:
            continue
        cnt[node_degree[u]] += 1
        if node_degree[v] != node_degree[u]:
            cnt[node_degree[v]] += 1
    off = np.zeros(k_size + 1, np.int64)
    for k in range(k_size):
        off[k + 1] = off[k] + cnt[k]
    us = np.empty(off[k_size], np.int64)
    vs = np.empty(off[k_size], np.int64)
    pos = off[:k_size].copy()
    for i in range(M):
        u = edges[i, 0]
        v = edges[i, 1]
        if u == v:
            continue
        ku = node_degree[u]
        kv = node_degree[v]
        us[pos[ku]] = u
        vs[pos[ku]] = v
        pos[ku] += 1
        if kv != ku:
            us[pos[kv]] = u
            vs[pos[kv]] = v
            pos[kv] += 1
    for k in range(k_size):
        if cnt[k] >= 2:
            if _family_has_disjoint_pair(us[off[k]:off[k + 1]], vs[off[k]:off[k + 1]], cnt[k]):
                return True
    return False


# -----------------------------------------------------------------------
# Proposals and swaps
# -----------------------------------------------------------------------

@numba.njit(cache=True)
def _propose(cur, node_degree, jdm, draws, max_draws):
    """Draw pairs of rows until a pair that can be swapped is found.

    Returns (found, draws, i1, i2, case). Each draw of (i1, i2) increases
    draws by 1; found is False if draws would exceed max_draws. See the
    module docstring for the conditions and the choice of the case.
    """
    M = cur.shape[0]
    while True:
        draws += 1
        if draws > max_draws:
            return False, draws, -1, -1, -1
        i1 = np.random.randint(0, M)
        i2 = np.random.randint(0, M)
        u1 = cur[i1, 0]
        v1 = cur[i1, 1]
        u2 = cur[i2, 0]
        v2 = cur[i2, 1]
        if u1 == v1 or u2 == v2 or u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
            continue
        if jdm == 0:
            return True, draws, i1, i2, np.random.randint(0, 2)
        c0 = node_degree[u1] == node_degree[u2] or node_degree[v1] == node_degree[v2]
        c1 = node_degree[u1] == node_degree[v2] or node_degree[v1] == node_degree[u2]
        if c0 and c1:
            return True, draws, i1, i2, np.random.randint(0, 2)
        if c0:
            return True, draws, i1, i2, 0
        if c1:
            return True, draws, i1, i2, 1


@numba.njit(cache=True)
def _creates_multi_edge(nlist, ncount, u1, v1, u2, v2, case):
    """Return True if one of the two new edges of the swap already exists."""
    if case == 0:
        return _has_edge(nlist, ncount, u1, v2) or _has_edge(nlist, ncount, u2, v1)
    return _has_edge(nlist, ncount, u1, u2) or _has_edge(nlist, ncount, v1, v2)


@numba.njit(cache=True)
def _apply_swap(cur, nlist, ncount, i1, i2, u1, v1, u2, v2, case):
    """Apply the swap to the adjacency lists and to rows i1 and i2 of cur.

    case 0: cur[i1] = (u1, v2), cur[i2] = (u2, v1).
    case 1: cur[i1] = (u1, u2), cur[i2] = (v1, v2).
    """
    _remove_edge_nlist(nlist, ncount, u1, v1)
    _remove_edge_nlist(nlist, ncount, u2, v2)
    if case == 0:
        _add_edge_nlist(nlist, ncount, u1, v2)
        _add_edge_nlist(nlist, ncount, u2, v1)
        cur[i1, 1] = v2
        cur[i2, 1] = v1
    else:
        _add_edge_nlist(nlist, ncount, u1, u2)
        _add_edge_nlist(nlist, ncount, v1, v2)
        cur[i1, 1] = u2
        cur[i2, 0] = v1


@numba.njit(cache=True)
def _swap_delta(nlist, ncount, node_degree, u1, v1, u2, v2, case, num_tri_to_add, classes):
    """Set num_tri_to_add to the change in the triangle counts per degree
    class caused by the swap (graph before the swap).

    Only the entries listed in classes are reset to 0. The change is written
    only at the degree classes of existing nodes, which classes contains, so
    the other entries stay 0.
    """
    for j in range(classes.shape[0]):
        num_tri_to_add[classes[j]] = 0
    if case == 0:
        _delta_case0(nlist, ncount, node_degree, u1, v1, u2, v2, num_tri_to_add)
    else:
        _delta_case1(nlist, ncount, node_degree, u1, v1, u2, v2, num_tri_to_add)


# -----------------------------------------------------------------------
# Mixing: every swap that keeps the graph simple is accepted
# -----------------------------------------------------------------------

@numba.njit(cache=True)
def mixing_loop(N, edges, node_degree, seed, n_trials, jdm, max_draws):
    """Randomize a simple graph by swaps that preserve the degrees or the JDM.

    Every attempt draws a pair of edges that can be swapped (module
    docstring) and applies the swap unless it would create a multi-edge. The
    probability of moving from one graph to another in one attempt equals
    that of the reverse move, so the uniform distribution on the simple
    graphs reachable by these swaps is stationary.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : int64 ndarray of shape (M, 2)
        Starting graph; must be simple. It is copied and not modified.
    node_degree : int64 ndarray of shape (N,)
        Degree of every node in edges.
    seed : int
        Seed passed to np.random.seed.
    n_trials : int
        Number of attempts.
    jdm : int
        0: degree-preserving swaps (d = 1). 1: swaps that also preserve the
        joint degree matrix (d = 2).
    max_draws : int
        Maximum number of pair draws.

    Returns
    -------
    out_edges : int64 ndarray of shape (M, 2)
        Randomized graph. The rows keep their order; a swap rewrites the end
        nodes of its two rows.
    n_attempts : int
        Number of attempts made.
    n_accepted : int
        Number of swaps applied.
    status : int
        STATUS_MAX_ATTEMPTS: n_trials attempts were made (also for
        n_trials = 0). STATUS_NO_PAIR: no pair of edges can be swapped, and no
        attempt was made. STATUS_MAX_DRAWS: max_draws was reached;
        n_attempts is the number of attempts completed before that.
    """
    np.random.seed(seed)
    cur = edges.copy()
    nlist, ncount = _build_nlist(N, cur, node_degree)
    if n_trials <= 0:
        return cur, 0, 0, STATUS_MAX_ATTEMPTS
    k_size = _max_degree(node_degree) + 1
    if not _has_rewirable_pair(cur, node_degree, k_size, jdm):
        return cur, 0, 0, STATUS_NO_PAIR

    draws = 0
    n_accepted = 0
    for t in range(n_trials):
        found, draws, i1, i2, case = _propose(cur, node_degree, jdm, draws, max_draws)
        if not found:
            return cur, t, n_accepted, STATUS_MAX_DRAWS
        u1 = cur[i1, 0]
        v1 = cur[i1, 1]
        u2 = cur[i2, 0]
        v2 = cur[i2, 1]
        if _creates_multi_edge(nlist, ncount, u1, v1, u2, v2, case):
            continue
        _apply_swap(cur, nlist, ncount, i1, i2, u1, v1, u2, v2, case)
        n_accepted += 1
    return cur, n_trials, n_accepted, STATUS_MAX_ATTEMPTS


# -----------------------------------------------------------------------
# Rewiring toward a target c(k) or average clustering coefficient
# -----------------------------------------------------------------------

@numba.njit(cache=True)
def _estimate_t0(cur, nlist, ncount, node_degree, tri_target, tri_cur, coeff, classes,
                 dist, jdm, avg_cc, n_proposals, draws, max_draws, num_tri_to_add):
    """Estimate the initial temperature of the annealing.

    Makes n_proposals proposals at the current graph without changing it,
    skips the ones that would create a multi-edge, and collects the positive
    increases of dist (computed as selected by avg_cc). Returns
    (found, draws, T0) with T0 = median of the collected increases / ln 2
    (0 if there is none). found is False if max_draws was reached.
    """
    ups = np.empty(n_proposals, dtype=np.float64)
    n_up = 0
    for t in range(n_proposals):
        found, draws, i1, i2, case = _propose(cur, node_degree, jdm, draws, max_draws)
        if not found:
            return False, draws, 0.0
        u1 = cur[i1, 0]
        v1 = cur[i1, 1]
        u2 = cur[i2, 0]
        v2 = cur[i2, 1]
        if _creates_multi_edge(nlist, ncount, u1, v1, u2, v2, case):
            continue
        _swap_delta(nlist, ncount, node_degree, u1, v1, u2, v2, case, num_tri_to_add, classes)
        new_dist, new_mismatch = _dist_mismatch(tri_target, tri_cur, num_tri_to_add,
                                                coeff, classes, avg_cc)
        increase = new_dist - dist
        if increase > 0.0:
            ups[n_up] = increase
            n_up += 1
    if n_up == 0:
        return True, draws, 0.0
    return True, draws, np.median(ups[:n_up]) / np.log(2.0)


@numba.njit(cache=True)
def rewiring_loop(N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix,
                  method, tol, max_draws, jdm, avg_cc):
    """Rewire a simple graph so that its c(k) (avg_cc=0) or its average
    clustering coefficient (avg_cc=1) approaches a target.

    The swaps preserve the degrees (jdm=0) or the joint degree matrix (jdm=1)
    and keep the graph simple (module docstring). The kernel keeps the
    triangle counts per degree class as integers, updates them by the exact
    change of each swap, and computes dist and norm (module docstring) from
    them.

    Parameters
    ----------
    N : int
        Number of nodes.
    edges : int64 ndarray of shape (M, 2)
        Starting graph; must be simple. It is copied and not modified.
    node_degree : int64 ndarray of shape (N,)
        Degree of every node in edges.
    tri_target : int64 ndarray of shape (k_size,)
        Target triangle counts per degree class, as returned by
        triangles_per_class for the original graph.
    coeff : float64 ndarray of shape (k_size,)
        With avg_cc=0, coeff[k] = 2 / (k * (k - 1)) / N_k for k >= 2 with
        N_k > 0, and 0 otherwise. With avg_cc=1, coeff[k] = 2 / (k * (k - 1))
        for k >= 2 with N_k > 0, and 0 otherwise.
    k_size : int
        Number of degree classes; must be larger than the maximum degree.
    seed : int
        Seed passed to np.random.seed.
    R : int
        Maximum number of attempts.
    n_mix : int
        Number of attempts inside the tolerance band (greedy and annealing).
    method : int
        METHOD_GREEDY (0): accept a swap if it does not increase dist.
        METHOD_STRICT (1): accept a swap only if it decreases dist.
        METHOD_ANNEALING (2): simulated annealing (see Notes).
    tol : float
        Tolerance on D = dist / norm. A negative value disables it.
    max_draws : int
        Maximum number of pair draws, including the draws made to estimate
        the initial temperature of the annealing.
    jdm : int
        0: degree-preserving swaps; the joint degree matrix is not
        constrained (d = 1.5). 1: swaps that preserve the joint degree matrix
        (d = 2.1 and 2.5).
    avg_cc : int
        0: the target is c(k), and dist is the sum of the per-class
        distances (d = 1.5 and 2.5). 1: the target is the average clustering
        coefficient, and dist is the absolute value of the sum of the signed
        per-class differences (d = 2.1). See the module docstring.

    Returns
    -------
    out_edges : int64 ndarray of shape (M, 2)
        Rewired graph. The rows keep their order; a swap rewrites the end
        nodes of its two rows.
    dist_init : float
        dist of the starting graph.
    dist_final : float
        dist of out_edges. It is bitwise equal to the value of the formula
        in the module docstring evaluated on the triangle counts of
        out_edges.
    norm : float
        Sum over k >= 2, in increasing k, of coeff[k] * tri_target[k].
    n_attempts : int
        Number of attempts made, at most R. The proposals used to estimate
        the initial temperature are not counted.
    n_accepted : int
        Number of accepted swaps, at most n_attempts. Swaps that leave dist
        unchanged, swaps inside the tolerance band and swaps that increase
        dist during the annealing are included.
    status : int
        STATUS_MAX_ATTEMPTS: R attempts were made, including the case in
        which R runs out inside the tolerance band, or R = 0.
        STATUS_TOLERANCE: stopped by the tolerance rule (see Notes).
        STATUS_NO_PAIR: no pair of edges can be swapped; no attempt was made.
        STATUS_MAX_DRAWS: max_draws was reached.

    Notes
    -----
    The tolerance is reached when tol >= 0 and either norm > 0 and
    dist / norm <= tol, or norm == 0 and no triangle is left.

    D = 0 means that the triangle counts equal the target (avg_cc=0), or
    that dist == 0.0 (avg_cc=1; the triangle counts can then differ from the
    target, see the module docstring).

    Checks at the start, in this order:

    1. METHOD_STRICT: if D = 0 or the tolerance is reached, return
       STATUS_TOLERANCE with no attempt.
    2. Other methods: if the tolerance is reached and n_mix == 0, return
       STATUS_TOLERANCE with no attempt.
    3. If R == 0, return STATUS_MAX_ATTEMPTS.
    4. If no pair of edges can be swapped, return STATUS_NO_PAIR.
    5. Other methods: if the tolerance is reached, start inside the band.

    Tolerance band (METHOD_GREEDY and METHOD_ANNEALING): once the tolerance
    is reached, at the start or after an accepted swap, the loop accepts a
    swap if and only if the tolerance stays reached, makes n_mix more
    attempts (the attempt that reached the band is not counted), and returns
    STATUS_TOLERANCE; if n_mix == 0, it returns STATUS_TOLERANCE when the
    band is reached. Inside the band, the graph moves only along swaps that
    keep the tolerance reached, so the output lies in the part of the band
    that such swaps reach from the graph at which the band was entered; if
    the band splits into several such parts, the output is not uniform over
    the whole band. METHOD_STRICT returns STATUS_TOLERANCE as soon as an
    accepted swap makes D = 0 or reaches the tolerance. In every case the
    total number of attempts is at most R.

    Annealing: unless the loop starts inside the band, the initial
    temperature T0 is the median of the positive increases of dist among
    T0_PROPOSALS proposals at the starting graph, divided by ln 2 (0 if no
    proposal increases dist). Proposals that would create a multi-edge are
    skipped, and the graph is not changed. With R_SA = floor(SA_FRACTION * R),
    attempt r < R_SA accepts a swap that does not increase dist, and a swap
    that increases dist by delta with probability exp(-delta / T), where
    T = T0 * SA_COOLING ** (-r / R_SA); a uniform random number is drawn only
    for such swaps. Before a swap that increases dist is applied to a state
    whose dist is the lowest so far, that state is copied. At attempt R_SA,
    if the copy has a lower dist than the current state, the graph returns
    to the copy. Attempts r >= R_SA, and all attempts if T0 = 0, use the
    greedy rule. Inside the band, the temperature and the copy are not used.
    dist is measured before normalization, so T0 and T are in the same unit
    as dist.
    """
    np.random.seed(seed)
    cur = edges.copy()
    nlist, ncount = _build_nlist(N, cur, node_degree)
    if k_size <= _max_degree(node_degree):
        raise ValueError("k_size must be larger than the maximum degree")
    if tri_target.shape[0] < k_size or coeff.shape[0] < k_size:
        raise ValueError("tri_target and coeff must have at least k_size entries")

    tri_cur = _triangles_from_nlist(N, nlist, ncount, node_degree, k_size)
    num_tri_to_add = np.zeros(k_size, dtype=np.int64)

    # Degree classes visited by the per-attempt loops, in increasing order:
    # the classes that contain a node and the classes k >= 2 with
    # tri_target[k] != 0. The entries of the other classes stay 0.
    in_use = np.zeros(k_size, dtype=np.bool_)
    for v in range(N):
        in_use[node_degree[v]] = True
    for k in range(2, k_size):
        if tri_target[k] != 0:
            in_use[k] = True
    classes = np.flatnonzero(in_use)

    norm = 0.0
    for k in range(2, k_size):
        norm += coeff[k] * tri_target[k]
    dist, mismatch = _dist_mismatch(tri_target, tri_cur, num_tri_to_add, coeff, classes,
                                    avg_cc)
    dist_init = dist

    # Checks at the start
    if method == METHOD_STRICT:
        if _at_target(dist, mismatch, avg_cc) or _reached(dist, mismatch, norm, tol):
            return cur, dist_init, dist, norm, 0, 0, STATUS_TOLERANCE
    elif _reached(dist, mismatch, norm, tol) and n_mix <= 0:
        return cur, dist_init, dist, norm, 0, 0, STATUS_TOLERANCE
    if R <= 0:
        return cur, dist_init, dist, norm, 0, 0, STATUS_MAX_ATTEMPTS
    if not _has_rewirable_pair(cur, node_degree, k_size, jdm):
        return cur, dist_init, dist, norm, 0, 0, STATUS_NO_PAIR
    in_band = False
    band_left = 0
    if method != METHOD_STRICT and _reached(dist, mismatch, norm, tol):
        in_band = True
        band_left = n_mix

    draws = 0
    T0 = 0.0
    if method == METHOD_ANNEALING and not in_band:
        found, draws, T0 = _estimate_t0(cur, nlist, ncount, node_degree, tri_target,
                                        tri_cur, coeff, classes, dist, jdm, avg_cc,
                                        T0_PROPOSALS, draws, max_draws, num_tri_to_add)
        if not found:
            return cur, dist_init, dist, norm, 0, 0, STATUS_MAX_DRAWS

    # Copy of the best state of the annealing (allocated only for annealing)
    R_SA = int(SA_FRACTION * R)
    if method == METHOD_ANNEALING:
        best_edges = np.empty_like(cur)
        best_tri = np.empty_like(tri_cur)
    else:
        best_edges = np.empty((0, 2), dtype=np.int64)
        best_tri = np.empty(0, dtype=np.int64)
    has_copy = False
    copy_dist = dist
    copy_mismatch = mismatch
    best_dist = dist

    n_attempts = 0
    n_accepted = 0
    status = STATUS_MAX_ATTEMPTS
    for r in range(R):
        was_in_band = in_band

        # End of the annealing phase: return to the best state if it is better
        if method == METHOD_ANNEALING and (not in_band) and r == R_SA:
            if has_copy and copy_dist < dist:
                for i in range(cur.shape[0]):
                    cur[i, 0] = best_edges[i, 0]
                    cur[i, 1] = best_edges[i, 1]
                for k in range(k_size):
                    tri_cur[k] = best_tri[k]
                _fill_nlist(nlist, ncount, cur, node_degree)
                dist = copy_dist
                mismatch = copy_mismatch

        found, draws, i1, i2, case = _propose(cur, node_degree, jdm, draws, max_draws)
        if not found:
            status = STATUS_MAX_DRAWS
            break
        n_attempts += 1
        u1 = cur[i1, 0]
        v1 = cur[i1, 1]
        u2 = cur[i2, 0]
        v2 = cur[i2, 1]

        if not _creates_multi_edge(nlist, ncount, u1, v1, u2, v2, case):
            _swap_delta(nlist, ncount, node_degree, u1, v1, u2, v2, case, num_tri_to_add,
                        classes)
            new_dist, new_mismatch = _dist_mismatch(tri_target, tri_cur, num_tri_to_add,
                                                    coeff, classes, avg_cc)

            if in_band:
                accept = _reached(new_dist, new_mismatch, norm, tol)
            elif method == METHOD_GREEDY:
                accept = new_dist <= dist
            elif method == METHOD_STRICT:
                accept = new_dist < dist
            elif r >= R_SA or T0 == 0.0 or new_dist <= dist:
                accept = new_dist <= dist
            else:
                T = T0 * SA_COOLING ** (-r / R_SA)
                accept = np.random.random() < np.exp(-(new_dist - dist) / T)

            if accept:
                # Keep a copy of the best state before moving uphill from it
                if (method == METHOD_ANNEALING and (not in_band) and r < R_SA
                        and dist <= best_dist and new_dist > dist):
                    for i in range(cur.shape[0]):
                        best_edges[i, 0] = cur[i, 0]
                        best_edges[i, 1] = cur[i, 1]
                    for k in range(k_size):
                        best_tri[k] = tri_cur[k]
                    copy_dist = dist
                    copy_mismatch = mismatch
                    has_copy = True

                _apply_swap(cur, nlist, ncount, i1, i2, u1, v1, u2, v2, case)
                for j in range(classes.shape[0]):
                    tri_cur[classes[j]] += num_tri_to_add[classes[j]]
                dist = new_dist
                mismatch = new_mismatch
                n_accepted += 1
                if dist < best_dist:
                    best_dist = dist

                if method == METHOD_STRICT:
                    if (_at_target(dist, mismatch, avg_cc)
                            or _reached(dist, mismatch, norm, tol)):
                        status = STATUS_TOLERANCE
                        break
                elif (not in_band) and _reached(dist, mismatch, norm, tol):
                    in_band = True
                    band_left = n_mix
                    if n_mix <= 0:
                        status = STATUS_TOLERANCE
                        break

        if was_in_band:
            band_left -= 1
            if band_left <= 0:
                status = STATUS_TOLERANCE
                break

    return cur, dist_init, dist, norm, n_attempts, n_accepted, status


@numba.njit(cache=True)
def rewiring_loop_d15(N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix,
                      method, tol, max_draws):
    """Rewiring for d = 1.5: rewiring_loop with jdm=0 and avg_cc=0.

    The swaps preserve the degree of every node and keep the graph simple;
    the joint degree matrix is not constrained. The target is c(k), and
    coeff[k] = 2 / (k * (k - 1)) / N_k for k >= 2 with N_k > 0 (0 otherwise).

    Parameters
    ----------
    N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix, method, tol, max_draws
        As in rewiring_loop.

    Returns
    -------
    out_edges, dist_init, dist_final, norm, n_attempts, n_accepted, status
        As in rewiring_loop. status is STATUS_MAX_ATTEMPTS, STATUS_TOLERANCE,
        STATUS_NO_PAIR or STATUS_MAX_DRAWS.
    """
    return rewiring_loop(N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix,
                         method, tol, max_draws, 0, 0)


@numba.njit(cache=True)
def rewiring_loop_d21(N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix,
                      method, tol, max_draws):
    """Rewiring for d = 2.1: rewiring_loop with jdm=1 and avg_cc=1.

    The swaps preserve the joint degree matrix (and hence the degree of every
    node) and keep the graph simple, as for d = 2.5. The target is the
    average clustering coefficient, and coeff[k] = 2 / (k * (k - 1)) for
    k >= 2 with N_k > 0 (0 otherwise). D = dist / norm is the relative
    difference between the average clustering coefficient and that of the
    target (module docstring).

    Parameters
    ----------
    N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix, method, tol, max_draws
        As in rewiring_loop.

    Returns
    -------
    out_edges, dist_init, dist_final, norm, n_attempts, n_accepted, status
        As in rewiring_loop. status is STATUS_MAX_ATTEMPTS, STATUS_TOLERANCE,
        STATUS_NO_PAIR or STATUS_MAX_DRAWS.
    """
    return rewiring_loop(N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix,
                         method, tol, max_draws, 1, 1)


@numba.njit(cache=True)
def rewiring_loop_d25(N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix,
                      method, tol, max_draws):
    """Rewiring for d = 2.5: rewiring_loop with jdm=1 and avg_cc=0.

    The swaps preserve the joint degree matrix (and hence the degree of every
    node) and keep the graph simple. The target is c(k), and
    coeff[k] = 2 / (k * (k - 1)) / N_k for k >= 2 with N_k > 0 (0 otherwise).

    Parameters
    ----------
    N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix, method, tol, max_draws
        As in rewiring_loop.

    Returns
    -------
    out_edges, dist_init, dist_final, norm, n_attempts, n_accepted, status
        As in rewiring_loop. status is STATUS_MAX_ATTEMPTS, STATUS_TOLERANCE,
        STATUS_NO_PAIR or STATUS_MAX_DRAWS.
    """
    return rewiring_loop(N, edges, node_degree, tri_target, coeff, k_size, seed, R, n_mix,
                         method, tol, max_draws, 1, 0)
