import random

import numpy as np
import scipy.sparse as sp

MATERIALISE_MAX_WEDGES = 2e7


def _one_level(N, strength, m, resolution, rng):
    """One Louvain local-moving phase on the implicit projection N N^T (no self-loops); return (labels, moved)."""
    n = N.shape[0]
    comm = np.arange(n)
    stot = strength.astype(np.float64).copy()
    Nt = N.T.tocsr()
    item_deg = np.asarray((N != 0).sum(axis=0)).ravel().astype(np.float64)
    wedges = float((item_deg * (item_deg - 1)).sum()) / 2.0
    A = None
    if wedges <= MATERIALISE_MAX_WEDGES:
        A = (N @ Nt).tocsr()
        A.setdiag(0)
        A.eliminate_zeros()
        indptr, indices, data = A.indptr, A.indices, A.data

    def neighbours(u):
        if A is not None:
            a, b = indptr[u], indptr[u + 1]
            return indices[a:b], data[a:b]
        r = N[u] @ Nt
        keep = r.indices != u
        return r.indices[keep], r.data[keep]

    order = list(range(n))
    rng.shuffle(order)
    two_m2 = 2.0 * m * m
    improvement = False
    nb_moves = 1
    while nb_moves > 0:
        nb_moves = 0
        for u in order:
            idx, w = neighbours(u)
            if idx.size == 0:
                continue
            own = comm[u]
            deg = strength[u]
            cs, inv = np.unique(comm[idx], return_inverse=True)
            wt = np.bincount(inv, weights=w)
            stot[own] -= deg
            pos = np.searchsorted(cs, own)
            w_own = wt[pos] if pos < cs.size and cs[pos] == own else 0.0
            remove_cost = -w_own / m + resolution * (stot[own] * deg) / two_m2
            gain = remove_cost + wt / m - resolution * (stot[cs] * deg) / two_m2
            k = int(np.argmax(gain))
            best = cs[k] if gain[k] > 0 else own
            stot[best] += deg
            if best != own:
                comm[u] = best
                improvement = True
                nb_moves += 1
    _, comm = np.unique(comm, return_inverse=True)
    return comm, improvement


def _aggregate(N, comm):
    """Sum the rows of N per community, so the aggregated projection is again N N^T."""
    n = N.shape[0]
    P = sp.csr_matrix((np.ones(n), (comm, np.arange(n))), shape=(comm.max() + 1, n))
    return (P @ N).tocsr()


def _modularity(M, kappa, stot, m, resolution):
    """Modularity of the projection M M^T with the self-pair weight kappa removed."""
    internal = (np.asarray(M.multiply(M).sum(axis=1)).ravel() - kappa) / 2.0
    return float((internal / m - resolution * (stot / (2.0 * m)) ** 2).sum())


def projection_louvain_labels(B, seed=42, resolution=1.0, threshold=1e-7,
                              return_info=False, weighting='count'):
    """Louvain on the object projection B B^T without building it ('count': shared items, 'newman': sum 1/(d_j-1)).
    Returns a label per row of B, plus an info dict (modularity, n_levels) if return_info.
    """
    B = sp.csr_matrix(B, dtype=np.float64)
    B.data[:] = 1.0
    n_obj = B.shape[0]
    d_item = np.asarray(B.sum(axis=0)).ravel()
    if weighting == 'newman':
        keep = d_item >= 2
        N0 = (B[:, keep] @ sp.diags(1.0 / np.sqrt(d_item[keep] - 1.0))).tocsr()
    elif weighting == 'count':
        N0 = B
    else:
        raise ValueError(weighting)
    k_obj = np.asarray(N0.multiply(N0).sum(axis=1)).ravel()
    strength0 = np.asarray(N0 @ np.asarray(N0.sum(axis=0)).ravel()).ravel() - k_obj
    strength0[np.asarray(B.sum(axis=1)).ravel() == 0] = 0.0
    m = strength0.sum() / 2.0
    labels = np.arange(n_obj)
    info = {'modularity': 0.0, 'n_levels': 0, 'total_weight': float(m)}
    if m <= 0:
        return (labels, info) if return_info else labels

    rng = random.Random(seed)
    N, strength, kappa = N0, strength0, k_obj
    mod = _modularity(N, kappa, strength, m, resolution)
    while True:
        comm, improvement = _one_level(N, strength, m, resolution, rng)
        if not improvement:
            break
        labels = comm[labels]
        info['n_levels'] += 1
        N = _aggregate(N, comm)
        strength = np.bincount(comm, weights=strength)
        kappa = np.bincount(comm, weights=kappa)
        new_mod = _modularity(N, kappa, strength, m, resolution)
        info['modularity'] = new_mod
        if new_mod - mod <= threshold:
            break
        mod = new_mod
    return (labels, info) if return_info else labels
