import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import networkx as nx

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUTPUT_DIR   = SCRIPT_DIR.parent / 'output' / 'local_centralization'

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import load_lego_bipartite


def build_incidence(part_list, set_list, incidence):
    """Sparse parts x sets 0/1 matrix (rows follow part_list, columns set_list)."""
    p2i = {p: i for i, p in enumerate(part_list)}
    s2i = {s: i for i, s in enumerate(set_list)}
    rows, cols = [], []
    for s, parts in incidence.items():
        si = s2i[s]
        for p in parts:
            if p in p2i:
                rows.append(p2i[p])
                cols.append(si)
    data = np.ones(len(rows), dtype=np.int32)
    return sp.csr_matrix((data, (rows, cols)),
                         shape=(len(part_list), len(set_list)))


def local_centralization(B):
    """Per-part stats on the part co-occurrence graph (B @ B.T): degree relative to mean/max neighbour degree,
    and nestedness = mean share of the part's sets it has in common with each higher-degree part."""
    n = B.shape[0]
    deg = np.asarray(B.sum(axis=1)).flatten().astype(np.float64)

    co_occ = (B @ B.T).tocsr()
    co_occ.setdiag(0)
    co_occ.eliminate_zeros()

    indptr  = co_occ.indptr
    indices = co_occ.indices
    data    = co_occ.data
    n_nbrs = np.diff(indptr).astype(np.int64)

    sorted_deg = np.sort(deg)
    n_higher = len(deg) - np.searchsorted(sorted_deg, deg, side='right')

    sum_nbr_deg = np.zeros(n)
    max_nbr_deg = np.zeros(n)
    sum_overlap_higher = np.zeros(n)
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        if e > s:
            nbr_deg = deg[indices[s:e]]
            sum_nbr_deg[i] = nbr_deg.sum()
            max_nbr_deg[i] = nbr_deg.max()
            mask = nbr_deg > deg[i]
            if mask.any():
                sum_overlap_higher[i] = data[s:e][mask].sum()

    with np.errstate(divide='ignore', invalid='ignore'):
        mean_nbr_deg = np.where(n_nbrs > 0, sum_nbr_deg / n_nbrs, 0.0)
        ratio_mean = np.where(mean_nbr_deg > 0, deg / mean_nbr_deg, np.nan)
        ratio_max  = np.where(max_nbr_deg  > 0, deg / max_nbr_deg,  np.nan)
        nestedness = np.where(
            (n_higher > 0) & (deg > 0),
            sum_overlap_higher / (n_higher * deg),
            np.nan,
        )

    return pd.DataFrame({
        'degree': deg.astype(np.int64),
        'n_2hop_neighbors': n_nbrs,
        'mean_neighbor_degree': mean_nbr_deg,
        'max_neighbor_degree': max_nbr_deg,
        'ratio_mean': ratio_mean,
        'ratio_max':  ratio_max,
        'nestedness': nestedness,
    })


def compute_kshell_parts(B):
    """k-shell (core number) of each part in the bipartite part-set graph built from B."""
    G = nx.Graph()
    n_parts, n_sets = B.shape
    G.add_nodes_from([('p', i) for i in range(n_parts)])
    G.add_nodes_from([('s', j) for j in range(n_sets)])
    coo = B.tocoo()
    G.add_edges_from(((('p', r), ('s', c)) for r, c in zip(coo.row, coo.col)))
    core = nx.core_number(G)
    return np.array([core[('p', i)] for i in range(n_parts)])


def plot_distribution(df, outdir):
    valid = df['ratio_mean'].notna() & (df['ratio_mean'] > 0)
    r = df.loc[valid, 'ratio_mean'].values

    lo, hi = r.min(), r.max()
    bins = np.logspace(np.log10(lo), np.log10(hi), 80)

    share_above = (r > 1).mean()
    median = np.median(r)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(r, bins=bins, color='steelblue',
            edgecolor='white', linewidth=0.4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.axvline(1, color='k', linestyle='--', linewidth=1.2,
               label='ratio = 1 (peer-level)')
    ax.axvline(median, color='crimson', linestyle=':', linewidth=1.2,
               label=f'median = {median:.3f}')
    ax.set_xlabel('deg(v) / mean deg(neighbour)')
    ax.set_ylabel('count')
    ax.set_title(
        f'Parts: local centralization ratio'
        f'   ({share_above:.1%} above peers, max = {r.max():.0f}×)'
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig(outdir / 'distribution_ratio_mean.png',
                dpi=150, bbox_inches='tight')
    plt.close()


def plot_ratio_vs_kshell(df, outdir):
    if 'k_shell' not in df.columns:
        return
    valid = df['ratio_mean'].notna() & (df['ratio_mean'] > 0)
    sub = df.loc[valid]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(sub['k_shell'], sub['ratio_mean'],
               s=5, alpha=0.2, color='steelblue')
    ax.set_yscale('log')
    ax.set_xlabel('k-shell')
    ax.set_ylabel('deg / mean neighbour deg')
    ax.set_title('Parts: local centralization vs k-shell')
    ax.axhline(1, color='k', linestyle='--', linewidth=1)
    plt.tight_layout()
    plt.savefig(outdir / 'ratio_vs_kshell_parts.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data_dir = PROJECT_ROOT / 'data'

    data = load_lego_bipartite(data_dir=data_dir)
    part_list = data['part_list']
    set_list  = data['set_list']
    incidence = data['incidence']

    B = build_incidence(part_list, set_list, incidence)
    print(f'B: {B.shape}, nnz={B.nnz}')

    t0 = time.time()
    print('Computing k-shell...')
    k_parts = compute_kshell_parts(B)
    print(f'  done in {time.time() - t0:.1f}s')

    t0 = time.time()
    print('Computing local centralization (parts)...')
    df = local_centralization(B)
    print(f'  done in {time.time() - t0:.1f}s')

    df.insert(0, 'part_num', part_list)
    df['k_shell'] = k_parts

    df.to_csv(OUTPUT_DIR / 'parts_local_centralization.csv', index=False)
    plot_distribution(df, OUTPUT_DIR)
    plot_ratio_vs_kshell(df, OUTPUT_DIR)

    print('\nTop-10 parts by ratio_mean (punch above peers):')
    cols = ['part_num', 'degree', 'n_2hop_neighbors',
            'mean_neighbor_degree', 'ratio_mean', 'k_shell']
    print(df.nlargest(10, 'ratio_mean')[cols].to_string(index=False))

    print('\nBottom-10 parts by ratio_mean (live among hubs):')
    valid = df['ratio_mean'].notna()
    print(df[valid].nsmallest(10, 'ratio_mean')[cols].to_string(index=False))

    print(f'\nSaved to {OUTPUT_DIR}/')


if __name__ == '__main__':
    main()
