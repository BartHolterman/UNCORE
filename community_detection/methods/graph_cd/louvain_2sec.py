import numpy as np
import networkx as nx
from itertools import combinations
from scipy.special import comb as choose


def run_louvain_2sec(H, n_nodes):
    """Louvain on the clique expansion of hypergraph H (each pair in a size-d edge gets weight 1/C(d,2)).
    Returns {'labels', 'n_communities'}; nodes missing from H become singletons.
    """
    nodes = sorted(H.get_nodes())
    edges = list(H.get_edges())
    G = nx.Graph()
    G.add_nodes_from(nodes)
    for e in edges:
        d = len(e)
        if d < 2:
            continue
        w = 1.0 / choose(d, 2)
        for u, v in combinations(e, 2):
            if G.has_edge(u, v):
                G[u][v]['weight'] += w
            else:
                G.add_edge(u, v, weight=w)
    comms = nx.community.louvain_communities(G, weight='weight', seed=42)
    full = np.full(n_nodes, -1, dtype=int)
    for cid, comm in enumerate(comms):
        for v in comm:
            if 0 <= v < n_nodes:
                full[v] = cid
    missing = np.where(full == -1)[0]
    next_id = len(comms)
    for v in missing:
        full[v] = next_id
        next_id += 1
    return {'labels': full, 'n_communities': next_id}
