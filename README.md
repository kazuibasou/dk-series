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
The dK-series produces randomized networks that preserve up to the individual node's degree, node's degree correlation, and node's clustering coefficient of the given unweighted network, depending on the parameter value *d* = 0, 1, 1.5, 2, or 2.5.
In general, the code runs fast for *d* = 0 and 1. For *d* = 2, it takes longer; most of the time is spent in the sampler that draws a simple graph with the joint degree matrix of the input. *d* = 1.5 and 2.5 rewire the outputs of *d* = 1 and *d* = 2, respectively, with up to `rewiring_coeff` × *M* swap attempts, where *M* is the number of edges. On the data sets in `data/`, which have up to 2,000 edges, one call of `randomize()` with the default arguments takes up to a few seconds for *d* = 2 and 2.5.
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
          method="greedy", tol=None, mixing_coeff=100, return_info=False,
          verbose=False)
```

With `num=1`, `randomize()` returns one int64 edge array of shape (M, 2); with `num > 1`, a list of `num` such arrays. With `return_info=True`, it returns `(result, info)`.

| Argument | Type | Description |
|---|---|---|
| `edges` | array_like of int, shape (M, 2) | Edge array of shape (M, 2) with node indices 0..N-1, e.g. as returned by `read_network()`. Each row is one edge. N is `edges.max() + 1`. |
| `d` | int or float | One of 0, 1, 1.5, 2, 2.5. Default 2. |
| `seed` | None, int or `numpy.random.Generator` | Seed passed to `numpy.random.default_rng`. The `num` samples are drawn one after another from a single generator, so with the same seed the result for `num=1` equals the first sample for `num > 1`. |
| `num` | int | Number of randomized networks. With `num=1` the function returns one edge array; with `num > 1` it returns a list of edge arrays. |
| `rewiring_coeff` | int or float | For d = 1.5 and 2.5: the rewiring makes at most R = `rewiring_coeff` × M attempts. Default 500. It can stop earlier when `tol` is given or when `method='strict'` reaches D = 0. |
| `simple` | bool | Default `True`. If `True`, the output is a simple graph (no self-loops or multi-edges), and the input must also be a simple graph. If `False`, d = 0, 1 and 2 use faster configuration-model-type constructions, and the output may contain self-loops and multi-edges. d = 1.5 and 2.5 support only `simple=True` because the degree-dependent clustering coefficient c(k) is defined for simple graphs. |
| `method` | str | For d = 1.5 and 2.5: acceptance rule of the rewiring. `'greedy'` (default) accepts a swap if it does not increase D. `'strict'` accepts a swap only if it decreases D, and stops when D reaches 0. `'annealing'` uses simulated annealing: the initial temperature is estimated from the data, the temperature is lowered geometrically over the first 90% of the attempts, the best state found is then restored, and the remaining 10% of the attempts use the `'greedy'` rule. With a small `rewiring_coeff`, `'annealing'` can end with a larger D than `'greedy'`, because it spends the first part of the attempts on exploration at high temperature. |
| `tol` | float or None | For d = 1.5 and 2.5. Default `None` (use all R attempts). With `'greedy'` or `'annealing'`, once D ≤ `tol`, the rewiring continues for `mixing_coeff` × M attempts, accepting only swaps that keep D ≤ `tol`, and then stops (at most R attempts in total). With `'strict'`, the rewiring stops as soon as D ≤ `tol`. |
| `mixing_coeff` | int or float | For `simple=True` with d = 1, 1.5, 2 and 2.5. Default 100. The graph drawn by the exact sampler for d = 1 (degrees) or d = 2 (joint degree matrix) is further randomized by `mixing_coeff` × M swap attempts that preserve the degrees (d = 1) or the joint degree matrix (d = 2) and keep the graph simple, which brings the output close to a uniform sample. For d = 2, graphs with many edges and a heavy-tailed degree distribution may need a larger value. For d = 1.5 and 2.5, this graph is the starting point of the rewiring, and `mixing_coeff` × M is also the number of attempts after D ≤ `tol` is reached (see `tol`). With 0, the sampler's output is used as is. For d = 1 and 2 it is not a uniform sample, and its log importance weight is returned in `info['log_weight']` when `return_info=True`. |
| `return_info` | bool | Default `False`. If `True`, return `(result, info)`, where `info` is a dict (a list of dicts if `num > 1`). |
| `verbose` | bool | Default `False`. If `True`, print progress messages. |

`rewiring_coeff`, `method` and `tol` are used only for d = 1.5 and 2.5, and `mixing_coeff` only for d = 1, 1.5, 2 and 2.5 with `simple=True`. For the other d, and for `simple=False`, these arguments are checked and then ignored. With d = 1.5 or 2.5, `simple=False` raises `ValueError`. The numbers of attempts `rewiring_coeff` × M and `mixing_coeff` × M are rounded down to integers. D, the distance that the rewiring minimizes, is defined under [Distance D and `tol`](#distance-d-and-tol).

#### Values of d

| d | Preserved statistics | Algorithm (`simple=True`, default) | `simple=False` |
|---|---|---|---|
| 0 | Number of nodes and number of edges | Uniformly random simple graph with N nodes and M edges | Random node pairs: the two end nodes of each edge are drawn independently and uniformly (self-loops and multi-edges possible) |
| 1 | Degree sequence | Sampler of Del Genio et al. [4], then `mixing_coeff` × M degree-preserving swap attempts | Configuration model |
| 1.5 | Degree sequence + degree-dependent clustering coefficient c(k) (targeted by rewiring) | Output of d = 1, then rewiring that moves c(k) toward that of the input | Not available |
| 2 | Degree sequence + joint degree matrix | Sampler of Bassler et al. [5], then `mixing_coeff` × M swap attempts that preserve the joint degree matrix | Stub matching that preserves the joint degree matrix |
| 2.5 | Degree sequence + joint degree matrix + c(k) (targeted by rewiring) | Output of d = 2, then rewiring that moves c(k) toward that of the input | Not available |

A swap takes two edges (u1, v1) and (u2, v2) with four distinct end nodes and replaces them by (u1, v2) and (u2, v1), or by (u1, u2) and (v1, v2). A swap that would create a multi-edge is rejected, so the graph stays simple.

For d = 1.5 and 2.5, the output of d = 1 (for d = 1.5) or d = 2 (for d = 2.5) is rewired by swaps that preserve the degree sequence (d = 1.5) or the joint degree matrix (d = 2.5) and keep the graph simple, so that the degree-dependent clustering coefficient c(k) approaches that of the input. The output is not guaranteed to be a uniform sample of the graphs with the preserved statistics.

d = 1.5 constrains the degree sequence and c(k), the same constraints as those of the "random c(k)" model of Colomer-de-Simón et al. [6]; d = 2.5 corresponds to their "random c(k), P(k, k')" model, which also preserves the joint degree distribution P(k, k'). d = 1.5 and d = 2 are not nested: d = 1.5 does not preserve the joint degree matrix, and d = 2 does not preserve c(k). The c(k) constraint of d = 1.5 can change the degree correlations.

#### Distance D and `tol`

The rewiring minimizes D, the normalized L1 distance between the degree-dependent clustering coefficient c'(k) of a graph and the c(k) of the input:

`D = sum_k |c'(k) - c(k)| / sum_k c(k)`

For the output of d = 1.5 and 2.5, D equals `compare(edges, result)['ddcc_l1']`. If the input has no triangles, D is 0 for a graph without triangles and inf for a graph with triangles.

With `tol` and `method='greedy'` or `'annealing'`, the attempts after D ≤ `tol` is reached (the attempts inside the tolerance band D ≤ `tol`) accept only swaps that keep D ≤ `tol`. If `tol` is close to the smallest D that the rewiring reaches, few of these swaps are accepted, so the output can stay close to the first graph that reached D ≤ `tol`; increasing `mixing_coeff` together with `rewiring_coeff` (all attempts count toward R) gives more accepted swaps inside the band.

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
| `initial_distance` | float or None | D of the graph at which the rewiring starts (d = 1.5 and 2.5). |
| `final_distance` | float or None | D of the output (d = 1.5 and 2.5). |
| `stop_reason` | str or None | Why the swaps stopped (see below). |
| `n_attempts` | int or None | Number of swap attempts. |
| `n_accepted` | int or None | Number of accepted swaps. |
| `log_weight` | float or None | For d = 1 and 2 with floor(`mixing_coeff` × M) = 0, the log importance weight of the output of the exact sampler, which is then returned as it is. |

For d = 0, and for `simple=False`, all six values are `None`. For d = 1 and 2, the distances are `None`, and `stop_reason`, `n_attempts` and `n_accepted` describe the mixing. For d = 1.5 and 2.5, they describe the rewiring, not the mixing that draws its starting graph, and `log_weight` is `None`. The proposals that estimate the initial temperature of `'annealing'` are not counted in `n_attempts`.

`stop_reason` takes one of three values:

- `'max_attempts'`: all planned attempts were made (for d = 1.5 and 2.5: all R attempts were made, including when R ran out inside the tolerance band), or the swaps stopped at the cap on pair draws (a warning is issued).
- `'tolerance'`: `'strict'` reached D ≤ `tol` (D = 0 if `tol` is `None`), or `'greedy'` or `'annealing'` reached D ≤ `tol` and then made `mixing_coeff` × M attempts inside the band.
- `'no_rewirable_pair'`: no pair of edges can be swapped, so no attempt was made (a warning is issued).

For d = 1.5 and 2.5, the mixing that draws the starting graph can also issue the warnings, while `info` describes the rewiring only; `stop_reason` then tells how the rewiring stopped.

#### Warnings

`randomize()` issues a `UserWarning` if no pair of edges can be swapped while preserving the degree sequence (d = 1 and 1.5) or the joint degree matrix (d = 2 and 2.5), as in a star or a triangle; no swap is then performed. It also issues a `UserWarning` if pairs of edges that can be swapped are so rare that the number of pair draws reaches its cap, 100 times the planned number of attempts; the swaps then stop before the planned number of attempts.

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

# Simulated annealing as the acceptance rule of the rewiring
rand_edges = dk_series.randomize(edges, d=2.5, seed=42, method="annealing")

# Once D <= 0.01, continue for mixing_coeff * M attempts inside the band D <= 0.01, then stop
rand_edges = dk_series.randomize(edges, d=2.5, seed=42, tol=0.01)

# 10 randomized networks, as a list of edge arrays
rand_list = dk_series.randomize(edges, d=2, seed=0, num=10)
```

---

### `compare(orig_edges, rand_edges, verbose=True)`

Compare the statistics of an original network and a randomized network. Unless `verbose=False`, the three distances are printed as a table.

```python
result = dk_series.compare(edges, rand_edges)
# result['degree_dist_l1'], result['jdm_l1'] and result['ddcc_l1'] are floats
```

Both networks are taken to have the nodes 0..N-1, where N is the largest node index in `orig_edges` and `rand_edges` plus 1. Nodes without edges have degree 0. Primes denote the randomized network.

- `degree_dist_l1 = sum_k |P'(k) - P(k)|`, where `P(k) = N_k / N` and N_k is the number of nodes of degree k. Range [0, 2]. It is 0 for d ≥ 1, which preserve the degree sequence.
- `jdm_l1 = sum_{k,l} |P'(k, l) - P(k, l)|`, where P(k, l) is the joint degree distribution: each of the M edges of a network is counted in both directions, as (k, l) and as (l, k), and the counts are divided by 2M, so that P(k, l) is symmetric and sums to 1. Range [0, 2]. It is 0 for d = 2 and 2.5; d = 1.5 does not preserve the joint degree matrix.
- `ddcc_l1 = sum_k |c'(k) - c(k)| / sum_k c(k)`, where `c(k) = 2 T_k / (k (k - 1) N_k)` and T_k is the number of triangles summed over the nodes of degree k (c(k) = 0 for k < 2 and for degrees that no node has). For a simple graph, c(k) is the average local clustering coefficient of the nodes of degree k. Range [0, inf) if the original network has triangles. If it has none, `ddcc_l1` is 0 when the randomized network has no triangles either, and inf otherwise. For d = 1.5 and 2.5, it equals the distance D that the rewiring minimizes: `info['final_distance'] == compare(edges, result)['ddcc_l1']`.

For multigraphs (outputs of `simple=False`), edges and triangles are counted with multiplicity, so c(k) can exceed 1. A triangle whose three edges have multiplicities m1, m2 and m3 is counted m1 × m2 × m3 times, and a self-loop adds 2 to the degree of its node and is not part of any triangle.

---

### `compare_multiple(orig_edges, rand_edges_list, verbose=True)`

Compare an original network with several randomized networks. `compare()` is applied to each randomized network, and the mean and the population standard deviation (ddof=0) of each distance over the samples are returned. Unless `verbose=False`, they are printed.

```python
rand_list = dk_series.randomize(edges, d=2, seed=0, num=10)
summary, results = dk_series.compare_multiple(edges, rand_list)
# summary['degree_dist_l1'] = {'mean': ..., 'std': ...}, and likewise for 'jdm_l1' and 'ddcc_l1'
# results: the result of compare() for each randomized network
```

`rand_edges_list` may also be a single edge array, as returned by `randomize()` with `num=1`; it is treated as one sample. If any sample gives `ddcc_l1` = inf, the mean of `ddcc_l1` is inf and its standard deviation is nan.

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

See [`tutorial.ipynb`](tutorial.ipynb) for a step-by-step walkthrough.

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
