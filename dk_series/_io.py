"""Reading and writing networks as edge-list files."""
import numpy as np


def read_network(filepath, *, verbose=False):
    """
    Read a network from an edge-list file.

    Each data line gives one edge as two integer node IDs separated by
    whitespace, e.g. ``0 1``. The file is read as follows.

    - Each line is stripped of leading and trailing whitespace. Blank lines
      and lines starting with ``#`` are skipped.
    - The first two columns of each line are read as integer node IDs,
      which must lie in the range of a signed 64-bit integer, -2**63 to
      2**63 - 1. Any further columns are ignored.
    - Each data line becomes one edge, as it is: self-loops, repeated edges
      and pairs such as ``u v`` and ``v u`` are all kept, so the number of
      edges equals the number of data lines.
    - The node IDs need not start at 0 or be consecutive. They are relabeled
      to 0..N-1 in ascending order of the original IDs.

    Parameters
    ----------
    filepath : str or path-like
        Path to the edge-list file.
    verbose : bool, optional
        If True, print the numbers of nodes and edges. Default False.

    Returns
    -------
    edges : ndarray of shape (M, 2), dtype int64
        Edges with node indices 0..N-1, one row per data line, in the order
        of the file.
    node_map : ndarray of shape (N,), dtype int64
        node_map[i] is the original ID of node i. The IDs are in ascending
        order.

    Raises
    ------
    ValueError
        If a data line does not start with two integer node IDs (the message
        gives the file name, the line number and the line), or if the file
        contains no edges.
    OverflowError
        If a node ID lies outside the range of a signed 64-bit integer.
    """
    edges_raw = []
    with open(filepath) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            try:
                u, v = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                raise ValueError(
                    f"{filepath}:{lineno}: expected two integer node IDs, got {line!r}"
                ) from None
            edges_raw.append((u, v))

    if not edges_raw:
        raise ValueError(f"No edges found in {filepath}")

    # Relabel the node IDs to 0..N-1 in ascending order
    nodes = sorted(set(n for e in edges_raw for n in e))
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    node_map = np.array(nodes, dtype=np.int64)
    edges = np.array(
        [(node_to_idx[u], node_to_idx[v]) for u, v in edges_raw],
        dtype=np.int64
    )

    N = len(nodes)
    M = len(edges)
    if verbose:
        print(f"Network loaded: {N} nodes, {M} edges")
    return edges, node_map


def write_network(filepath, edges, node_map):
    """
    Write a network to an edge-list file, using the original node IDs.

    Each row (u, v) of ``edges`` is written as one line
    ``node_map[u] node_map[v]``, in the order of the rows. Multi-edges and
    self-loops are written as they are. If ``edges`` has at least one row,
    read_network() reads the file back as one edge per row, with the same
    original IDs. An empty edge array gives an empty file, for which
    read_network() raises ValueError. Nodes without edges do not appear in
    the file. An existing file at ``filepath`` is overwritten.

    Parameters
    ----------
    filepath : str or path-like
        Path to the output file.
    edges : array_like of shape (M, 2)
        Edges with node indices 0..N-1.
    node_map : array_like of shape (N,)
        node_map[i] is the original ID of node i, as returned by
        read_network().
    """
    with open(filepath, 'w') as f:
        for u, v in edges:
            orig_u = int(node_map[u])
            orig_v = int(node_map[v])
            f.write(f"{orig_u} {orig_v}\n")
