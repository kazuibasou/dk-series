"""
Conversion of edge arrays to NetworkX and igraph graphs.

networkx and igraph are optional dependencies. Each is imported only when
the corresponding function is called.
"""
import warnings

import numpy as np


def _default_num_nodes(edges, node_map):
    """Return len(node_map), or the largest node index + 1 (0 without edges)."""
    if node_map is not None:
        return len(node_map)
    arr = np.asarray(edges)
    return int(arr.max()) + 1 if arr.size > 0 else 0


def to_networkx(edges, node_map=None, N=None, *, multigraph=False):
    """
    Convert an edge array to a NetworkX graph.

    All N nodes are added before the edges, so nodes without edges are kept.

    Parameters
    ----------
    edges : array_like of shape (M, 2), or iterable of pairs (u, v)
        Edges with node indices 0..N-1, e.g. as returned by randomize().
    node_map : array_like of shape (N,), optional
        node_map[i] is the original ID of node i, as returned by
        read_network(). If given, node i is labeled int(node_map[i]);
        otherwise it is labeled i.
    N : int, optional
        Number of nodes. Default: len(node_map) if node_map is given,
        otherwise the largest node index in ``edges`` plus 1 (0 if there are
        no edges).
    multigraph : bool, optional
        If True, return a networkx.MultiGraph, which keeps every row of
        ``edges`` as a separate edge. Default False.

    Returns
    -------
    G : networkx.Graph or networkx.MultiGraph
        With the default networkx.Graph, multi-edges are merged into single
        edges, and a UserWarning gives the number of merged edges.
        Self-loops are kept in both cases.

    Notes
    -----
    Requires networkx.
    """
    import networkx as nx
    if not isinstance(edges, np.ndarray):
        # An iterator can be read only once, and np.asarray() does not turn
        # an iterator or a set into an (M, 2) array
        edges = list(edges)
    if N is None:
        N = _default_num_nodes(edges, node_map)
    G = nx.MultiGraph() if multigraph else nx.Graph()
    if node_map is not None:
        G.add_nodes_from(int(node_map[i]) for i in range(N))
        edge_list = [(int(node_map[u]), int(node_map[v])) for u, v in edges]
    else:
        G.add_nodes_from(range(N))
        edge_list = [(int(u), int(v)) for u, v in edges]
    G.add_edges_from(edge_list)
    if not multigraph:
        merged = len(edge_list) - G.number_of_edges()
        if merged > 0:
            warnings.warn(
                f"{merged} duplicate edge(s) were merged into single edges by "
                "networkx.Graph; pass multigraph=True to keep them.",
                UserWarning, stacklevel=2)
    return G


def to_igraph(edges, N=None, node_map=None):
    """
    Convert an edge array to an igraph graph.

    The graph is undirected and has N vertices, where vertex i is node i, so
    nodes without edges are kept. Multi-edges and self-loops are kept as
    they are.

    Parameters
    ----------
    edges : array_like of shape (M, 2), or iterable of pairs (u, v)
        Edges with node indices 0..N-1, e.g. as returned by randomize().
    N : int, optional
        Number of vertices. Default: len(node_map) if node_map is given,
        otherwise the largest node index in ``edges`` plus 1 (0 if there are
        no edges).
    node_map : array_like of shape (N,), optional
        node_map[i] is the original ID of node i, as returned by
        read_network(). If given, the original IDs (int) are stored in the
        vertex attribute 'name'.

    Returns
    -------
    g : igraph.Graph

    Raises
    ------
    TypeError
        If N is neither None nor an integer, e.g. when node_map is passed as
        the second positional argument; pass it as node_map=node_map.

    Notes
    -----
    Requires igraph.
    """
    if N is not None and (isinstance(N, (bool, np.bool_))
                          or not isinstance(N, (int, np.integer))):
        raise TypeError(
            f"N must be an integer or None; got {type(N).__name__}. "
            "To pass node_map, use to_igraph(edges, node_map=node_map)."
        )
    import igraph as ig
    if not isinstance(edges, np.ndarray):
        # An iterator can be read only once, and np.asarray() does not turn
        # an iterator or a set into an (M, 2) array
        edges = list(edges)
    if N is None:
        N = _default_num_nodes(edges, node_map)
    g = ig.Graph(n=N, edges=[(int(u), int(v)) for u, v in edges])
    if node_map is not None:
        g.vs['name'] = [int(node_map[i]) for i in range(N)]
    return g
