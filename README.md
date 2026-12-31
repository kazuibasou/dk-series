<h1 align="center">
dK-series <br/>  
<i>A family of reference models for unweighted graphs</i>
</h1>

<p align="center">
<a href="https://github.com/kazuibasou/dk-series/blob/main/LICENSE" target="_blank">
<img alt="License: MIT" src="https://img.shields.io/github/license/kazuibasou/dk-series">
</a>

</p>


# dK-series

dK-series [1, 2, 3] is a family of randomization methods (a.k.a. reference models and null models) for unweighted graphs (or pairwise networks).
The dK-series produces randomized networks that preserve statistics of the given unweighted network up to the parameter value *d*. The dK-series is nested [1]: the statistics constrained for each *d* include those for every smaller *d*. *d* = 0 constrains the numbers of nodes and edges, *d* = 1 also each node's degree, and *d* = 2 also the degree correlation (the joint degree matrix). The fractional values *d* = 2.1 [1] and *d* = 2.5 [1, 3], between 2 and 3, add a clustering statistic to *d* = 2: the average clustering coefficient (*d* = 2.1) or the degree-dependent clustering coefficient c(k) (*d* = 2.5). The code moves this clustering statistic toward that of the input by rewiring, which need not reach it, so the output can differ from the input in this statistic (see [Values of d](#values-of-d)).
The package also provides *d* = 1.5, which is not part of the dK-series of [1–3]. It corresponds to the "random c(k)" model of [6]: it preserves each node's degree and targets c(k) by rewiring, but does not preserve the joint degree matrix. *d* = 1.5 is not nested with *d* = 2 or 2.1.
In general, the code runs fast for *d* = 0 and 1. For *d* = 2, it takes longer; most of the time is spent in the sampler that draws a simple graph with the joint degree matrix of the input. *d* = 1.5 rewires the output of *d* = 1, and *d* = 2.1 and 2.5 rewire the output of *d* = 2, with up to `rewiring_coeff` × *M* swap attempts, where *M* is the number of edges. On the data sets in `data/`, which have up to 2,000 edges, one call of `randomize()` with the default arguments takes up to a few seconds for *d* = 2, 2.1 and 2.5.
We provide a Python implementation of the dK-series.

## Citation

If you use dk-series in your research, please cite the following papers:

- Kazuki Nakajima, Kazuyuki Shudo, Naoki Masuda. Randomizing hypergraphs preserving degree
  correlation and local clustering. IEEE Transactions on Network Science and Engineering
  9(3), 1139–1153 (2022). https://doi.org/10.1109/TNSE.2021.3133380
- Kazuki Nakajima, Kazuyuki Shudo. Social graph restoration via random walk sampling.
  In Proceedings of the 2022 IEEE 38th International Conference on Data Engineering
  (ICDE) (2022). https://doi.org/10.1109/ICDE53745.2022.00065
- Takumi Sakiyama, Kazuki Nakajima, Masaki Aida. Efficient intervention in the spread of
  misinformation in social networks. IEEE Access 12, 133489–133498 (2024).
  https://doi.org/10.1109/ACCESS.2024.3459830

```bibtex
@article{nakajima2022randomizing,
  author  = {Nakajima, Kazuki and Shudo, Kazuyuki and Masuda, Naoki},
  title   = {Randomizing Hypergraphs Preserving Degree Correlation and Local Clustering},
  journal = {IEEE Transactions on Network Science and Engineering},
  volume  = {9}, number = {3}, pages = {1139--1153}, year = {2022},
  doi     = {10.1109/TNSE.2021.3133380}
}
@inproceedings{nakajima2022social,
  author    = {Nakajima, Kazuki and Shudo, Kazuyuki},
  title     = {Social Graph Restoration via Random Walk Sampling},
  booktitle = {2022 IEEE 38th International Conference on Data Engineering (ICDE)},
  year      = {2022},
  doi       = {10.1109/ICDE53745.2022.00065}
}
@article{sakiyama2024efficient,
  author  = {Sakiyama, Takumi and Nakajima, Kazuki and Aida, Masaki},
  title   = {Efficient Intervention in the Spread of Misinformation in Social Networks},
  journal = {IEEE Access},
  volume  = {12}, pages = {133489--133498}, year = {2024},
  doi     = {10.1109/ACCESS.2024.3459830}
}
```

# What's new

- December 2026 (version 2.1.0): Added *d* = 2.1, which preserves the joint degree matrix and moves the average clustering coefficient toward that of the input [1]. `compare()` and `compare_multiple()` also return the distance `avg_cc_l1`, the relative difference of the average clustering coefficients. The default `method` of the rewiring for *d* = 1.5, 2.1 and 2.5 is now `'annealing'`, which we recommend; it was `'greedy'` in version 2.0.0 (see [Choosing `method`](#choosing-method)). The tutorial now covers *d* = 2.1 and the outputs that reach D = 0. In our regression tests (504 calls on three networks, with `method` given explicitly), the outputs of *d* = 0, 1, 1.5, 2 and 2.5 were identical to those of version 2.0.0 for the same arguments and seed.
- December 2026 (version 2.0.0): `randomize()` returns a simple graph by default (`simple=True`; the default was `False` in the first release, tagged v1.0.0). For *d* = 1 and 2, the output of the exact sampler is further randomized by swaps that preserve the degrees or the joint degree matrix (`mixing_coeff`). The arguments `method`, `tol`, `mixing_coeff`, `return_info` and `verbose` were added. The same arguments and seed can give results different from those of the first release.
- March 2026: We released a Python package `dk_series`. The package supports all *d* values (0, 1, 1.5, 2, 2.5) and provides exact simple graph sampling for *d* = 1 [[Del Genio et al. *PLOS ONE* (2010)]](https://doi.org/10.1371/journal.pone.0010012) and *d* = 2 [[Bassler et al. *New Journal of Physics* (2015)]](https://doi.org/10.1088/1367-2630/17/8/083052). The rewiring for *d* = 1.5 and 2.5 is accelerated with [Numba](https://numba.pydata.org/).

---

## Requirements

- Python 3.10+
- NumPy
- Numba
- (Optional) NetworkX — for `to_networkx()` and the tutorial
- (Optional) igraph — for `to_igraph()` and the tutorial
- (Optional) matplotlib and Jupyter — for the tutorial
- (Optional) pytest — for the tests

Numba compiles some functions of the package when they are first called, which takes several seconds in total. The compiled code is cached on disk, so later sessions start quickly.

## Installation

Clone the repository and install the package with pip:

```bash
git clone https://github.com/kazuibasou/dk-series.git
cd dk-series
pip install .
```

For an editable install, use `pip install -e .` instead.
The extras `networkx`, `igraph` and `test` install optional dependencies together with the package; `test` installs pytest, NetworkX and igraph. For example (add `-e` for an editable install):

```bash
pip install ".[networkx,igraph]"
```

## Quick start

Run the examples from the repository root; the data sets are in `data/`.

```python
import dk_series

# 1. Load a network
edges, node_map = dk_series.read_network("data/soc-karate.txt")

# 2. Randomize (d=2: preserves the joint degree matrix)
rand_edges = dk_series.randomize(edges, d=2, seed=42)

# 3. Compare statistics with the original
dk_series.compare(edges, rand_edges)
```

---

## API Reference

### `read_network(filepath, *, verbose=False)`

Read a network from an edge-list file.

```python
edges, node_map = dk_series.read_network("data/soc-karate.txt")
# edges   : int64 ndarray of shape (M, 2) with node indices 0..N-1, one row per data line
# node_map: int64 ndarray of shape (N,); node_map[i] is the original ID of node i
```

Each data line gives one edge as two integer node IDs separated by whitespace:

```
0 1
0 4
1 2
2 3
3 4
```

- Leading and trailing whitespace is ignored. Blank lines and lines starting with `#` are skipped.
- Node IDs must be integers in the range of a signed 64-bit integer; an ID outside this range raises `OverflowError`. Only the first two columns of each line are used.
- Node IDs need not start at 0 or be consecutive. They are relabeled to 0..N-1 in ascending order of the original IDs.
- The file is read as is: self-loops and duplicate edges (including a pair written as both `u v` and `v u`) are kept, one edge per data line.
- With `verbose=True`, the numbers of nodes and edges are printed.
- `ValueError` is raised if a data line does not start with two integer node IDs (the message gives the file name, the line number and the line) or if the file contains no edges.

`randomize()` with `simple=True` (the default) raises `ValueError` for input with self-loops or duplicate edges. The message gives their counts and a command that removes them:

```python
import numpy as np

edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
```

The command keeps the node indices, so `node_map` still applies. With `simple=False` (d = 0, 1 and 2), `randomize()` treats each row of `edges` as one edge, so the input may be a multigraph.

---

### `write_network(filepath, edges, node_map)`

Write a randomized network to a file using the original node IDs.

```python
dk_series.write_network("outputs/rand_karate.txt", rand_edges, node_map)
```

---

### `randomize(edges, d=2, ...)`

Generate random networks that preserve the dK-series statistics of a network up to d.

```python
randomize(edges, d=2, seed=None, num=1, rewiring_coeff=500, simple=True, *,
          method="annealing", tol=None, mixing_coeff=100, return_info=False,
          verbose=False)
```

With `num=1`, `randomize()` returns one int64 edge array of shape (M, 2); with `num > 1`, a list of `num` such arrays. With `return_info=True`, it returns `(result, info)`.

| Argument | Type | Description |
|---|---|---|
| `edges` | array_like of int, shape (M, 2) | Edge array of shape (M, 2) with node indices 0..N-1, e.g. as returned by `read_network()`. Each row is one edge. N is `edges.max() + 1`. |
| `d` | int or float | One of 0, 1, 1.5, 2, 2.1, 2.5. Default 2. A NumPy floating-point value is compared with these values rounded to its precision, so `numpy.float32(2.1)` selects 2.1. See [Values of d](#values-of-d). |
| `seed` | None, int or `numpy.random.Generator` | Seed passed to `numpy.random.default_rng`. The `num` samples are drawn one after another from a single generator, so with the same seed the result for `num=1` equals the first sample for `num > 1`. With the same versions of dk_series, NumPy and Numba on the same platform, the same seed gives the same output. |
| `num` | int | Number of randomized networks. With `num=1` the function returns one edge array; with `num > 1` it returns a list of edge arrays. |
| `rewiring_coeff` | int or float | For d = 1.5, 2.1 and 2.5: the rewiring makes at most R = `rewiring_coeff` × M attempts. Default 500. It can stop earlier when `tol` is given or when `method='strict'` reaches D = 0. |
| `simple` | bool | Default `True`. If `True`, the output is a simple graph (no self-loops or multi-edges), and the input must also be a simple graph. If `False`, d = 0, 1 and 2 use faster configuration-model-type constructions, and the output may contain self-loops and multi-edges. d = 1.5, 2.1 and 2.5 support only `simple=True`: the rewiring is implemented for simple graphs, for which c(k) and the average clustering coefficient c_avg have their usual meaning (`compare()` also measures multigraphs, in which c(k) and c_avg can exceed 1). |
| `method` | str | For d = 1.5, 2.1 and 2.5: acceptance rule of the rewiring. `'annealing'` (default, recommended) uses simulated annealing: the initial temperature is estimated from the data, the temperature is lowered geometrically over the first 90% of the attempts, the best state found is then restored, and the remaining 10% of the attempts use the `'greedy'` rule. With a small `rewiring_coeff`, `'annealing'` can end with a larger D than `'greedy'`, because it spends the first part of the attempts on exploration at high temperature. `'greedy'` (the default up to version 2.0.0) accepts a swap if it does not increase D. `'strict'` accepts a swap only if it decreases D, and stops when D reaches 0 (for d = 2.1, when D evaluates to exactly 0.0; see [Distance D and `tol`](#distance-d-and-tol)). See [Choosing `method`](#choosing-method). |
| `tol` | float or None | For d = 1.5, 2.1 and 2.5. Default `None` (use all R attempts). With `'greedy'` or `'annealing'`, once D ≤ `tol`, the rewiring continues for `mixing_coeff` × M attempts, accepting only swaps that keep D ≤ `tol`, and then stops (at most R attempts in total). With `'strict'`, the rewiring stops as soon as D ≤ `tol`. For d = 2.1, a small positive `tol` such as 1e-12 also treats graphs whose D differs from 0 only by a rounding error as reaching the target (see [Distance D and `tol`](#distance-d-and-tol)). |
| `mixing_coeff` | int or float | For `simple=True` with d = 1, 1.5, 2, 2.1 and 2.5. Default 100. The graph drawn by the exact sampler for d = 1 (degrees) or d = 2 (joint degree matrix) is further randomized by `mixing_coeff` × M swap attempts that preserve the degrees (d = 1) or the joint degree matrix (d = 2) and keep the graph simple, which brings the output close to a uniform sample. For d = 2, graphs with many edges and a heavy-tailed degree distribution may need a larger value. For d = 1.5, 2.1 and 2.5, this graph (that of d = 1 for d = 1.5, and that of d = 2 for d = 2.1 and 2.5) is the starting point of the rewiring, and `mixing_coeff` × M is also the number of attempts after D ≤ `tol` is reached (see `tol`). With 0, the sampler's output is used as is. For d = 1 and 2 it is not a uniform sample, and its log importance weight is returned in `info['log_weight']` when `return_info=True`. |
| `return_info` | bool | Default `False`. If `True`, return `(result, info)`, where `info` is a dict (a list of dicts if `num > 1`). |
| `verbose` | bool | Default `False`. If `True`, print progress messages. |

`rewiring_coeff`, `method` and `tol` are used only for d = 1.5, 2.1 and 2.5, and `mixing_coeff` only for d = 1, 1.5, 2, 2.1 and 2.5 with `simple=True`. For the other d, and for `simple=False`, these arguments are checked and then ignored. With d = 1.5, 2.1 or 2.5, `simple=False` raises `ValueError`. The numbers of attempts `rewiring_coeff` × M and `mixing_coeff` × M are rounded down to integers. D, the distance that the rewiring reduces, is defined under [Distance D and `tol`](#distance-d-and-tol).

#### Values of d

| d | Preserved statistics | Algorithm (`simple=True`, default) | `simple=False` |
|---|---|---|---|
| 0 | Number of nodes and number of edges | Uniformly random simple graph with N nodes and M edges | Random node pairs: the two end nodes of each edge are drawn independently and uniformly (self-loops and multi-edges possible) |
| 1 | Degree sequence | Sampler of Del Genio et al. [4], then `mixing_coeff` × M degree-preserving swap attempts | Configuration model |
| 1.5 | Degree sequence + degree-dependent clustering coefficient c(k) (targeted by rewiring). Not part of the dK-series of [1–3] (see below) | Output of d = 1, then rewiring that moves c(k) toward that of the input | Not available |
| 2 | Degree sequence + joint degree matrix | Sampler of Bassler et al. [5], then `mixing_coeff` × M swap attempts that preserve the joint degree matrix | Stub matching that preserves the joint degree matrix |
| 2.1 | Degree sequence + joint degree matrix + average clustering coefficient c_avg (targeted by rewiring) | Output of d = 2, then rewiring that moves c_avg toward that of the input | Not available |
| 2.5 | Degree sequence + joint degree matrix + c(k) (targeted by rewiring) | Output of d = 2, then rewiring that moves c(k) toward that of the input | Not available |

A swap takes two edges (u1, v1) and (u2, v2) with four distinct end nodes and replaces them by (u1, v2) and (u2, v1), or by (u1, u2) and (v1, v2). A swap that would create a multi-edge is rejected, so the graph stays simple.

For d = 1.5, 2.1 and 2.5, the output of d = 1 (for d = 1.5) or d = 2 (for d = 2.1 and 2.5) is rewired by swaps that preserve the degree sequence (d = 1.5) or the joint degree matrix (d = 2.1 and 2.5) and keep the graph simple, so that a clustering statistic approaches that of the input: c(k) for d = 1.5 and 2.5, and c_avg for d = 2.1. The rewiring reduces the distance D defined under [Distance D and `tol`](#distance-d-and-tol). With the same `seed` and `mixing_coeff`, d = 2.1 and 2.5 start the rewiring from the same graph.

d = 0, 1, 2, 2.1 and 2.5 belong to the dK-series as defined by Orsini et al. [1] and are nested. Orsini et al. [1] define 2.1K- and 2.5K-random graphs as 2K-random graphs (d = 2) with given values of c_avg and of c(k), respectively. Given the numbers N_k of nodes of degree k, which the joint degree matrix fixes, c(k) determines `c_avg = sum_k N_k c(k) / N`, so the constraints of d = 2.5 imply those of d = 2.1: for a given input, 2K-graphs ⊇ 2.1K-graphs ⊇ 2.5K-graphs as sets of graphs [1].

The definitions of [1] and [6] fix c_avg and c(k) exactly. [1] generates such graphs by "dk-targeting" rewiring, which drives the graph toward the target value of c_avg or c(k). The rewiring here likewise moves c(k) or c_avg toward the values of the input and need not reach them: the output has exactly the c(k) of the input (d = 1.5 and 2.5) only when D = 0, and exactly the c_avg of the input (d = 2.1) only when D is 0 up to a rounding error (see [Distance D and `tol`](#distance-d-and-tol)). The output is not guaranteed to be a uniform sample of the graphs that satisfy these constraints.

d = 1.5 is not part of the dK-series of [1–3]. It constrains the degree sequence and c(k), the same constraints as those of the "random c(k)" model of Colomer-de-Simón et al. [6]; d = 2.5 corresponds to their "random c(k), P(k, k')" model, which also preserves the joint degree distribution P(k, k'). d = 1.5 is not nested with d = 2 or 2.1: d = 1.5 does not preserve the joint degree matrix, and d = 2 and 2.1 do not preserve c(k). Its constraints include those of d = 1 and are included in those of d = 2.5. The c(k) constraint of d = 1.5 can change the degree correlations.

#### Distance D and `tol`

The rewiring tries to minimize D, the distance between a clustering statistic of a graph and that of the input. Primes denote the graph.

For d = 1.5 and 2.5, D is the normalized L1 distance between the degree-dependent clustering coefficient c'(k) of the graph and the c(k) of the input:

`D = sum_k |c'(k) - c(k)| / sum_k c(k)`

For d = 2.1, D is the relative difference between the average clustering coefficient c_avg' of the graph and the c_avg of the input:

`D = |c_avg' - c_avg| / c_avg`

Here `c_avg = (1/N) sum_v c_v`, where `c_v = 2 t_v / (k_v (k_v - 1))` is the local clustering coefficient of node v, k_v is its degree, t_v is the number of triangles that contain v, and c_v = 0 if k_v < 2, as in `networkx.average_clustering` with the default `count_zeros=True`.

For the output, D equals `compare(edges, result)['ddcc_l1']` (d = 1.5 and 2.5) or `compare(edges, result)['avg_cc_l1']` (d = 2.1). If the input has no triangles, D is 0 for a graph without triangles and inf for a graph with triangles.

For d = 2.1, D is evaluated in floating-point arithmetic as `|sum_k w_k (T_k - T'_k)| / sum_k w_k T_k`, where T_k and T'_k are the numbers of triangles summed over the nodes of degree k in the input and in the graph, w_k = 2 / (k (k - 1)), and the sums run over k ≥ 2. A graph whose c_avg equals that of the input in exact arithmetic, but whose T'_k differ from the T_k, can get a tiny positive D instead of 0, because the terms of the sum cancel only up to rounding. D = 0, at which `'strict'` stops, and D ≤ `tol` with `tol=0` are therefore reached only when D evaluates to exactly 0.0, as it does when T'_k = T_k for every k. A small positive `tol`, such as 1e-12, treats such graphs as reaching the target. D can also evaluate to exactly 0.0 when some T'_k differ from the T_k. Because of rounding, a D of 0.0 or at the level of rounding errors strongly suggests, but does not prove, that c_avg' = c_avg. To check this exactly, compute `sum_v 2 t_v / (k_v (k_v - 1))` over the nodes of degree at least 2 for both graphs in rational arithmetic, for example with `fractions.Fraction` and the triangle counts of `networkx.triangles`.

With `tol` and `method='greedy'` or `'annealing'`, the attempts after D ≤ `tol` is reached (the attempts inside the tolerance band D ≤ `tol`) accept only swaps that keep D ≤ `tol`. If `tol` is close to the smallest D that the rewiring reaches, few of these swaps are accepted, so the output can stay close to the first graph that reached D ≤ `tol`; increasing `mixing_coeff` together with `rewiring_coeff` (all attempts count toward R) gives more accepted swaps inside the band.

#### Choosing `method`

The default and recommended `method` is `'annealing'`. Up to version 2.0.0, the default was `'greedy'`; pass `method='greedy'` to reproduce the results of version 2.0.0.

For d = 1.5 and 2.5, the output has exactly the c(k) of the input only when D = 0. To use only such outputs, pass `tol=0` and keep the outputs with `info['final_distance'] == 0` (see the example below). The fraction of the runs that reach D = 0 depends on the network, so more runs than samples may be needed. Section 9 of the [tutorial](tutorial.ipynb) shows an example.

When you report results, give `method`, `tol`, `rewiring_coeff`, `mixing_coeff`, `seed` and the version of dk_series.

#### Node indices

N = `edges.max() + 1` is the number of nodes: for d = 0, indices that do not appear in `edges` are also nodes of the random graph, and for d ≥ 1, memory and time grow with N. The node indices should therefore be 0..N-1 without gaps, as returned by `read_network()`. Other indices can be relabeled as follows; `edges_relabeled` is the relabeled edge array, and `nodes[i]` is the original index of node i:

```python
import numpy as np

nodes, inverse = np.unique(edges, return_inverse=True)
edges_relabeled = inverse.reshape(-1, 2)
```

#### Information on a run

With `return_info=True`, `info` is a dict with six keys (with `num > 1`, a list of `num` dicts, one per sample):

| Key | Type | Description |
|---|---|---|
| `initial_distance` | float or None | D of the graph at which the rewiring starts (d = 1.5, 2.1 and 2.5). |
| `final_distance` | float or None | D of the output (d = 1.5, 2.1 and 2.5). |
| `stop_reason` | str or None | Why the swaps stopped (see below). |
| `n_attempts` | int or None | Number of swap attempts. |
| `n_accepted` | int or None | Number of accepted swaps. |
| `log_weight` | float or None | For d = 1 and 2 with floor(`mixing_coeff` × M) = 0, the log importance weight of the output of the exact sampler, which is then returned as it is. |

For d = 0, and for `simple=False`, all six values are `None`. For d = 1 and 2, the distances are `None`, and `stop_reason`, `n_attempts` and `n_accepted` describe the mixing. For d = 1.5, 2.1 and 2.5, they describe the rewiring, not the mixing that draws its starting graph, and `log_weight` is `None`. The proposals that estimate the initial temperature of `'annealing'` are not counted in `n_attempts`.

`stop_reason` takes one of three values:

- `'max_attempts'`: all planned attempts were made (for d = 1.5, 2.1 and 2.5: all R attempts were made, including when R ran out inside the tolerance band), or the swaps stopped at the cap on pair draws (a warning is issued).
- `'tolerance'`: `'strict'` reached D ≤ `tol` (D = 0 if `tol` is `None`), or `'greedy'` or `'annealing'` reached D ≤ `tol` and then made `mixing_coeff` × M attempts inside the band.
- `'no_rewirable_pair'`: no pair of edges can be swapped, so no attempt was made (a warning is issued).

For d = 1.5, 2.1 and 2.5, the mixing that draws the starting graph can also issue the warnings, while `info` describes the rewiring only; `stop_reason` then tells how the rewiring stopped.

#### Warnings

`randomize()` issues a `UserWarning` if no pair of edges can be swapped while preserving the degree sequence (d = 1 and 1.5) or the joint degree matrix (d = 2, 2.1 and 2.5), as in a star or a triangle; no swap is then performed. It also issues a `UserWarning` if pairs of edges that can be swapped are so rare that the number of pair draws reaches its cap, 100 times the planned number of attempts; the swaps then stop before the planned number of attempts.

#### Examples

```python
import dk_series

edges, node_map = dk_series.read_network("data/soc-karate.txt")

# Default: d=2 and simple=True
rand_edges = dk_series.randomize(edges, seed=42)

# simple=False (only d = 0, 1 and 2): faster; the output may contain self-loops and multi-edges
rand_multi = dk_series.randomize(edges, d=2, seed=42, simple=False)

# d=2.5, with information on the rewiring
rand_edges, info = dk_series.randomize(edges, d=2.5, seed=42, return_info=True)
print(info["final_distance"], info["stop_reason"])

# 'greedy', the default up to version 2.0.0, as the acceptance rule of the rewiring
rand_edges = dk_series.randomize(edges, d=2.5, seed=42, method="greedy")

# Once D <= 0.01, continue for mixing_coeff * M attempts inside the band D <= 0.01, then stop
rand_edges = dk_series.randomize(edges, d=2.5, seed=42, tol=0.01)

# d=2.5 with tol=0: keep only the outputs that reach D = 0, whose c(k) equals that of the input
# (see "Choosing method"; here at most 400 runs for 100 samples)
import numpy as np

rng = np.random.default_rng(0)   # a Generator passed as seed advances from run to run
exact_samples = []
for _ in range(400):
    rand_edges, info = dk_series.randomize(edges, d=2.5, seed=rng, tol=0, return_info=True)
    if info["final_distance"] == 0:
        exact_samples.append(rand_edges)
        if len(exact_samples) == 100:
            break

# d=2.1: the rewiring targets the average clustering coefficient c_avg instead of c(k);
# tol=1e-12: a D that differs from 0 only by a rounding error also counts as reaching the target
rand_edges, info = dk_series.randomize(edges, d=2.1, seed=42, tol=1e-12, return_info=True)
print(info["final_distance"], info["stop_reason"])

# 10 randomized networks, as a list of edge arrays
rand_list = dk_series.randomize(edges, d=2, seed=0, num=10)
```

---

### `compare(orig_edges, rand_edges, verbose=True)`

Compare the statistics of an original network and a randomized network. Unless `verbose=False`, the four distances are printed as a table.

```python
result = dk_series.compare(edges, rand_edges)
# result['degree_dist_l1'], result['jdm_l1'], result['ddcc_l1'] and result['avg_cc_l1']
# are floats, in this order
```

Both networks are taken to have the nodes 0..N-1, where N is the largest node index in `orig_edges` and `rand_edges` plus 1. Nodes without edges have degree 0. Primes denote the randomized network.

- `degree_dist_l1 = sum_k |P'(k) - P(k)|`, where `P(k) = N_k / N` and N_k is the number of nodes of degree k. Range [0, 2]. It is 0 for d ≥ 1, which preserve the degree sequence.
- `jdm_l1 = sum_{k,l} |P'(k, l) - P(k, l)|`, where P(k, l) is the joint degree distribution: each of the M edges of a network is counted in both directions, as (k, l) and as (l, k), and the counts are divided by 2M, so that P(k, l) is symmetric and sums to 1. Range [0, 2]. It is 0 for d = 2, 2.1 and 2.5; d = 1.5 does not preserve the joint degree matrix.
- `ddcc_l1 = sum_k |c'(k) - c(k)| / sum_k c(k)`, where `c(k) = 2 T_k / (k (k - 1) N_k)` and T_k is the number of triangles summed over the nodes of degree k (c(k) = 0 for k < 2 and for degrees that no node has). For a simple graph, c(k) is the average local clustering coefficient of the nodes of degree k. Range [0, inf) if the original network has triangles. If it has none, `ddcc_l1` is 0 when the randomized network has no triangles either, and inf otherwise. For d = 1.5 and 2.5, it equals the distance D that the rewiring reduces: `info['final_distance'] == compare(edges, result)['ddcc_l1']`.
- `avg_cc_l1 = |c_avg' - c_avg| / c_avg`, where `c_avg = (1/N) sum_v c_v` is the average clustering coefficient, c_v is the local clustering coefficient of node v, and c_v = 0 for the nodes of degree less than 2, as in `networkx.average_clustering` with the default `count_zeros=True`. Both networks have the same N, so `avg_cc_l1` does not depend on N. N c_avg is computed as `sum_{k >= 2} 2 T_k / (k (k - 1))` from the same T_k as c(k). Range [0, inf) if the original network has triangles. If it has none, `avg_cc_l1` is 0 when the randomized network has no triangles either, and inf otherwise. For d = 2.1, it equals the distance D that the rewiring reduces: `info['final_distance'] == compare(edges, result)['avg_cc_l1']`. As for D, two networks with the same c_avg but different T_k can give a tiny positive value instead of 0 (see [Distance D and `tol`](#distance-d-and-tol)).

For multigraphs (outputs of `simple=False`), edges and triangles are counted with multiplicity, so c(k) and c_avg can exceed 1. A triangle whose three edges have multiplicities m1, m2 and m3 is counted m1 × m2 × m3 times, and a self-loop adds 2 to the degree of its node and is not part of any triangle.

---

### `compare_multiple(orig_edges, rand_edges_list, verbose=True)`

Compare an original network with several randomized networks. `compare()` is applied to each randomized network, and the mean and the population standard deviation (ddof=0) of each distance over the samples are returned. Unless `verbose=False`, they are printed.

```python
rand_list = dk_series.randomize(edges, d=2, seed=0, num=10)
summary, results = dk_series.compare_multiple(edges, rand_list)
# summary['degree_dist_l1'] = {'mean': ..., 'std': ...},
# and likewise for 'jdm_l1', 'ddcc_l1' and 'avg_cc_l1'
# results: the result of compare() for each randomized network
```

`rand_edges_list` may also be a single edge array, as returned by `randomize()` with `num=1`; it is treated as one sample. If any sample gives inf for `ddcc_l1` or `avg_cc_l1`, the mean of that distance is inf and its standard deviation is nan.

---

### `to_networkx(edges, node_map=None, N=None, *, multigraph=False)`

Convert an edge array to a NetworkX graph.

```python
import networkx as nx

G = dk_series.to_networkx(rand_edges, node_map)   # node i is labeled node_map[i]
print(nx.average_clustering(G))

# Keep the multi-edges of an output of simple=False
multi_edges = dk_series.randomize(edges, d=1, seed=42, simple=False)
G_multi = dk_series.to_networkx(multi_edges, node_map, multigraph=True)
```

- All N nodes are added before the edges, so nodes without edges are kept. By default, N is `len(node_map)` if `node_map` is given, and otherwise the largest node index in `edges` plus 1.
- If `node_map` is given, node i is labeled `int(node_map[i])`; otherwise it is labeled i.
- With the default `multigraph=False`, the result is a `networkx.Graph`: multi-edges are merged into single edges, and a `UserWarning` gives the number of merged edges. With `multigraph=True`, the result is a `networkx.MultiGraph`, which keeps every row of `edges` as a separate edge. Self-loops are kept in both cases.

---

### `to_igraph(edges, N=None, node_map=None)`

Convert an edge array to an igraph graph.

```python
g = dk_series.to_igraph(rand_edges, node_map=node_map)
print(g.transitivity_undirected())
```

The graph is undirected and has N vertices, where vertex i is node i, so nodes without edges are kept. Multi-edges and self-loops are kept as they are. N may be omitted: by default, it is `len(node_map)` if `node_map` is given, and otherwise the largest node index in `edges` plus 1. If `node_map` is given, the original IDs are stored in the vertex attribute `'name'`. Pass `node_map` by keyword, as above: the second positional argument is `N`, and an array passed there raises `TypeError`.

---

## Tutorial notebook

See [`tutorial.ipynb`](tutorial.ipynb) for a step-by-step walkthrough. Section 9 of the notebook shows how to keep only the outputs of *d* = 2.5 that reach D = 0.

## Tests

From the repository root:

```bash
pip install -e ".[test]"
pytest
```

---

## References

[1] Orsini, C., Dankulov, M., Colomer-de-Simón, P. et al. Quantifying randomness in real networks. Nat. Commun. 6, 8627 (2015). [<a href="https://doi.org/10.1038/ncomms9627">paper</a>]

[2] Mahadevan, P., Krioukov, D., Fall, K., & Vahdat, A. Systematic topology analysis and generation using degree correlations. SIGCOMM Comput. Commun. Rev., 36(4), 135–146 (2006). [<a href="https://doi.org/10.1145/1151659.1159930">paper</a>]

[3] Gjoka, M., Kurant, M., & Markopoulou, A. 2.5K-graphs: From sampling to generation. Proceedings IEEE INFOCOM, pp. 1968–1976 (2013). [<a href="https://doi.org/10.1109/INFCOM.2013.6566997">paper</a>]

[4] Del Genio, C. I., Kim, H., Toroczkai, Z., & Bassler, K. E. Efficient and exact sampling of simple graphs with given arbitrary degree sequence. PLOS ONE, 5(4), e10012 (2010). [<a href="https://doi.org/10.1371/journal.pone.0010012">paper</a>]

[5] Bassler, K. E., Del Genio, C. I., Erdős, P. L., Miklós, I., & Toroczkai, Z. Exact sampling of graphs with prescribed degree correlations. New Journal of Physics, 17(8), 083052 (2015). [<a href="https://doi.org/10.1088/1367-2630/17/8/083052">paper</a>]

[6] Colomer-de-Simón, P., Serrano, M. Á., Beiró, M. G., Alvarez-Hamelin, J. I., & Boguñá, M. Deciphering the global organization of clustering in real complex networks. Sci. Rep. 3, 2517 (2013). [<a href="https://doi.org/10.1038/srep02517">paper</a>]

## License

This source code is released under the MIT License, see [LICENSE](LICENSE).

## Contact

- Kazuki Nakajima (https://kazuibasou.github.io/index_en.html)
- kazuibasou[at]gmail.com
