import numpy as np
import networkx as nx
from scipy import sparse

from .louvain import bipartite_louvain


def _sides(G):
    """Split nodes into the two sides via the 'bipartite' attribute, else by 2-colouring."""
    attr = nx.get_node_attributes(G, 'bipartite')
    if len(attr) == G.number_of_nodes() and attr:
        rows = [n for n in G if attr[n] == 0]
        cols = [n for n in G if attr[n] == 1]
        return rows, cols
    color = {}
    for comp_root in G:
        if comp_root in color:
            continue
        color[comp_root] = 0
        stack = [comp_root]
        while stack:
            n = stack.pop()
            for nb in G[n]:
                if nb not in color:
                    color[nb] = 1 - color[n]
                    stack.append(nb)
    rows = [n for n in G if color[n] == 0]
    cols = [n for n in G if color[n] == 1]
    return rows, cols


def _biadjacency(G, rows, cols, weight):
    """Return (biadjacency B, row degrees, column degrees, total weight, row index, column index)."""
    ri = {n: i for i, n in enumerate(rows)}
    ci = {n: j for j, n in enumerate(cols)}
    rdx, cdx, vals = [], [], []
    for u, v, data in G.edges(data=True):
        w = data.get(weight, 1.0) if weight else 1.0
        if u in ri and v in ci:
            rdx.append(ri[u]); cdx.append(ci[v]); vals.append(w)
        elif v in ri and u in ci:
            rdx.append(ri[v]); cdx.append(ci[u]); vals.append(w)
    B = sparse.csr_matrix((vals, (rdx, cdx)), shape=(len(rows), len(cols)))
    k = np.asarray(B.sum(axis=1)).ravel()
    d = np.asarray(B.sum(axis=0)).ravel()
    return B, k, d, float(B.sum()), ri, ci


def _onehot(labels, n_comm):
    n = len(labels)
    return sparse.csr_matrix((np.ones(n), (np.arange(n), labels)), shape=(n, n_comm))


def _argmax_update(S, deg_this, other_comm_deg, m):
    """BRIM half-step: move each node to the community maximising its links minus k_i * D_c / m."""
    n = S.shape[0]
    S = S.tocsr()
    rows = np.repeat(np.arange(n), np.diff(S.indptr))
    vals = S.data - deg_this[rows] * other_comm_deg[S.indices] / m

    new_lab = np.full(n, -1, dtype=int)
    best = np.full(n, -np.inf)
    if vals.size:
        order = np.lexsort((vals, rows))
        sr = rows[order]
        last = np.ones(sr.size, dtype=bool)
        last[:-1] = sr[:-1] != sr[1:]
        sel = order[last]
        new_lab[rows[sel]] = S.indices[sel]
        best[rows[sel]] = vals[sel]

    gmin = int(np.argmin(other_comm_deg))
    empty_val = -deg_this * other_comm_deg[gmin] / m
    new_lab[empty_val > best] = gmin
    new_lab[new_lab == -1] = gmin
    return new_lab


def _q_from_labels(Bcoo, k, d, m, row_lab, col_lab, c):
    """Barber's bipartite modularity for given row and column labels."""
    same = row_lab[Bcoo.row] == col_lab[Bcoo.col]
    tr = float(Bcoo.data[same].sum())
    Ck = np.bincount(row_lab, weights=k, minlength=c)
    Cd = np.bincount(col_lab, weights=d, minlength=c)
    return (tr - Ck @ Cd / m) / m


def _seed_labels(G, rows, cols, weight, seed, init):
    """Initial labels from init if given, else label propagation (Louvain if it finds < 2 communities)."""
    if init is not None:
        comms = sorted({init[n] for n in G})
        cidx = {cm: i for i, cm in enumerate(comms)}
        row_lab = np.array([cidx[init[n]] for n in rows], dtype=int)
        col_lab = np.array([cidx[init[n]] for n in cols], dtype=int)
        return row_lab, col_lab, len(comms)
    comms = list(nx.community.asyn_lpa_communities(G, weight=weight, seed=seed))
    if len(comms) < 2:
        comms = nx.community.louvain_communities(G, weight=weight, seed=seed)
    node_lab = {n: cid for cid, comm in enumerate(comms) for n in comm}
    c = max(len(comms), 1)
    row_lab = np.array([node_lab.get(n, 0) for n in rows], dtype=int)
    col_lab = np.array([node_lab.get(n, 0) for n in cols], dtype=int)
    return row_lab, col_lab, c


def barber_brim(G, seed=42, max_iter=200, weight='weight', init=None):
    """Barber's BRIM: alternate row/column updates to maximise bipartite modularity.
    Returns {node: community}; isolated nodes get their own community.
    """
    rows, cols = _sides(G)
    if not rows or not cols or G.number_of_edges() == 0:
        return {n: 0 for n in G}

    B, k, d, m, ri, ci = _biadjacency(G, rows, cols, weight)
    if m <= 0:
        return {n: 0 for n in G}
    Bcoo = B.tocoo()
    Bt = B.T.tocsr()

    row_lab, col_lab, c = _seed_labels(G, rows, cols, weight, seed, init)
    q = _q_from_labels(Bcoo, k, d, m, row_lab, col_lab, c)

    for _ in range(max_iter):
        dT = np.bincount(col_lab, weights=d, minlength=c)
        new_row = _argmax_update(B @ _onehot(col_lab, c), k, dT, m)
        kR = np.bincount(new_row, weights=k, minlength=c)
        new_col = _argmax_update(Bt @ _onehot(new_row, c), d, kR, m)
        q_new = _q_from_labels(Bcoo, k, d, m, new_row, new_col, c)
        converged = (np.array_equal(new_row, row_lab)
                     and np.array_equal(new_col, col_lab)) or q_new - q <= 1e-9
        row_lab, col_lab, q = new_row, new_col, q_new
        if converged:
            break

    row_final, col_final = row_lab.copy(), col_lab.copy()
    nxt = c
    for arr, deg in ((row_final, k), (col_final, d)):
        z = np.where(deg == 0)[0]
        arr[z] = np.arange(nxt, nxt + z.size)
        nxt += z.size

    mapping = {n: int(row_final[i]) for n, i in ri.items()}
    mapping.update({n: int(col_final[j]) for n, j in ci.items()})
    relabel = {old: new for new, old in enumerate(sorted(set(mapping.values())))}
    return {n: relabel[cid] for n, cid in mapping.items()}


def louvain_brim(G, seed=42, max_iter=200, weight='weight'):
    """BRIM seeded with a plain Louvain partition."""
    init = bipartite_louvain(G, seed=seed)
    return barber_brim(G, seed=seed, max_iter=max_iter, weight=weight, init=init)


def barber_modularity(G, mapping, weight='weight'):
    """Barber's bipartite modularity Q_B of a {node: community} mapping."""
    rows, cols = _sides(G)
    if not rows or not cols or G.number_of_edges() == 0:
        return 0.0
    B, k, d, m, ri, ci = _biadjacency(G, rows, cols, weight)
    if m <= 0:
        return 0.0
    comms = sorted({mapping[n] for n in G})
    cidx = {cm: i for i, cm in enumerate(comms)}
    row_lab = np.array([cidx[mapping[n]] for n in rows], dtype=int)
    col_lab = np.array([cidx[mapping[n]] for n in cols], dtype=int)
    return _q_from_labels(B.tocoo(), k, d, m, row_lab, col_lab, len(comms))
