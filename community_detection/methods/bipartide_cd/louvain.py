import networkx as nx
from networkx.algorithms import bipartite


def bipartite_louvain(G, seed=42):
    """Unweighted Louvain on G ignoring bipartiteness; return {node: community}."""
    comms = nx.community.louvain_communities(G, weight=None, seed=seed)
    mapping = {}
    for cid, comm in enumerate(comms):
        for node in comm:
            mapping[node] = cid
    return mapping


def projection_louvain(G, side_nodes, seed=42):
    """Louvain on the weighted one-mode projection of G onto side_nodes; return {node: community}."""
    P = bipartite.weighted_projected_graph(G, side_nodes)
    comms = nx.community.louvain_communities(P, weight='weight', seed=seed)
    mapping = {node: -1 for node in side_nodes}
    for cid, comm in enumerate(comms):
        for node in comm:
            mapping[node] = cid
    next_id = len(comms)
    for node, c in mapping.items():
        if c == -1:
            mapping[node] = next_id
            next_id += 1
    return mapping
