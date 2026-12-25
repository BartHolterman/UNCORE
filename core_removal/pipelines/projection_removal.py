import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.characterize_core import load
from core_removal.pipelines.core_removal_nmi import compute_theme_metrics
from core_removal.pipelines.cutoff_sweep import EXPECTED_SIZES
from community_detection.methods.bipartide_cd.projection import projection_louvain_labels

OUT = ROOT / 'core_removal' / 'output' / 'sbm_headtohead'
CRIT = ROOT / 'core_removal' / 'output' / 'cutoff' / 'criteria_real.csv'
NX_MAX_PAIRS = 1.5e6


def picks():
    """Map each dataset to its cut-off removal % (absQ_max criterion, degree ranker)."""
    d = pd.read_csv(CRIT)
    d = d[(d.ranker == 'degree') & (d.criterion == 'absQ_max')]
    return {r.dataset: float(r.pick) for r in d.itertuples()}


def prepare(dataset):
    """Load a dataset as a binary object x item CSR matrix; return (B, labels, item columns ranked by degree)."""
    data, _ = load(dataset, exclude_nonbuilding=(dataset == 'lego'))
    inc, set_list, part_list = data['incidence'], data['set_list'], data['part_list']
    labels = np.asarray(data['set_theme_labels'])
    if dataset in EXPECTED_SIZES and (len(set_list), len(part_list)) != EXPECTED_SIZES[dataset]:
        raise SystemExit(f'[{dataset}] unexpected graph size -- wrong filter?')
    df = compute_theme_metrics(data['set_parts_df'])
    df = df.loc[df.index.intersection(part_list)]
    ranked = df['degree'].sort_values(ascending=False).index.tolist()
    s2i = {s: i for i, s in enumerate(set_list)}
    p2i = {p: j for j, p in enumerate(part_list)}
    rows, cols = [], []
    for s, parts in inc.items():
        if s not in s2i:
            continue
        for p in parts:
            if p in p2i:
                rows.append(s2i[s]); cols.append(p2i[p])
    B = sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                      shape=(len(set_list), len(part_list)))
    B.data[:] = 1.0
    rank_idx = np.array([p2i[p] for p in ranked])
    print(f'[{dataset}] {B.shape[0]:,} objects / {B.shape[1]:,} items / {B.nnz:,} edges',
          flush=True)
    return B, labels, rank_idx


def residual(B, rank_idx, pct):
    """Drop the top pct % ranked item columns; return (residual matrix, n_removed)."""
    n_items = B.shape[1]
    n_rm = int(round(pct / 100.0 * n_items))
    keep = np.ones(n_items, dtype=bool)
    keep[rank_idx[:n_rm]] = False
    return B[:, keep].tocsr(), n_rm


def score(labels, pred):
    """Return (ARI, NMI) against labels, ignoring unlabelled (-1) objects."""
    mask = labels >= 0
    return (float(adjusted_rand_score(labels[mask], pred[mask])),
            float(normalized_mutual_info_score(labels[mask], pred[mask])))


def run(datasets, seeds, out_csv, weighting='count'):
    """Projection-Louvain ARI/NMI at 0 %, 5 % and the cut-off pick per seed; resumes from out_csv."""
    P = picks()
    rows = pd.read_csv(out_csv).to_dict('records') if out_csv.exists() else []
    done = {(r['dataset'], float(r['pct_removed']), int(r['seed'])) for r in rows}
    for ds in datasets:
        B, labels, rank_idx = prepare(ds)
        for pct in sorted({0.0, 5.0, P[ds]}):
            Br, n_rm = residual(B, rank_idx, pct)
            n_iso = int((np.asarray(Br.sum(axis=1)).ravel() == 0).sum())
            for seed in seeds:
                if (ds, pct, seed) in done:
                    continue
                t0 = time.time()
                pred, info = projection_louvain_labels(Br, seed=seed, return_info=True,
                                                       weighting=weighting)
                ari, nmi = score(labels, pred)
                rows.append({'dataset': ds, 'pct_removed': pct, 'n_removed': n_rm,
                             'seed': seed, 'ARI': ari, 'NMI': nmi,
                             'n_comm': int(len(np.unique(pred))), 'n_isolated': n_iso,
                             'Q_projection': info['modularity'],
                             'n_levels': info['n_levels'],
                             'seconds': round(time.time() - t0, 1)})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                print(f'  [{ds} {pct:>4}% seed {seed}] ARI={ari:.4f} NMI={nmi:.4f} '
                      f'n_comm={rows[-1]["n_comm"]} isolated={n_iso} '
                      f'Q={info["modularity"]:.4f} ({rows[-1]["seconds"]:.0f}s)', flush=True)
    print(f'saved {out_csv}')


def validate(datasets, seeds, out_csv, weighting='count'):
    """Compare the implicit projection Louvain with networkx Louvain on the explicit projection (Q, ARI, NMI)."""
    import networkx as nx
    P = picks()
    rows = []
    for ds in datasets:
        B, labels, rank_idx = prepare(ds)
        for pct in sorted({0.0, 5.0, P[ds]}):
            Br, _ = residual(B, rank_idx, pct)
            if weighting == 'newman':
                d = np.asarray(Br.sum(axis=0)).ravel()
                k2 = d >= 2
                Bk = Br[:, k2]
                A = (Bk @ sp.diags(1.0 / (d[k2] - 1)) @ Bk.T).tocsr()
            else:
                A = (Br @ Br.T).tocsr()
            A.setdiag(0); A.eliminate_zeros()
            if A.nnz / 2 > NX_MAX_PAIRS:
                print(f'  [{ds} {pct}%] {A.nnz / 2:.3g} pairs: too large for networkx, skipped')
                continue
            G = nx.from_scipy_sparse_array(A, edge_attribute='weight')
            for seed in seeds:
                comms = nx.community.louvain_communities(G, weight='weight', seed=seed)
                pred_nx = np.empty(B.shape[0], dtype=int)
                for c, members in enumerate(comms):
                    pred_nx[list(members)] = c
                q_nx = nx.community.modularity(G, comms, weight='weight') if A.nnz else 0.0
                pred, info = projection_louvain_labels(Br, seed=seed, return_info=True,
                                                       weighting=weighting)
                ours = [set(np.where(pred == c)[0].tolist()) for c in np.unique(pred)]
                q_ours_nx = nx.community.modularity(G, ours, weight='weight') if A.nnz else 0.0
                a_nx, n_nx = score(labels, pred_nx)
                a_us, n_us = score(labels, pred)
                rows.append({'dataset': ds, 'pct_removed': pct, 'seed': seed,
                             'pairs': A.nnz // 2,
                             'Q_networkx': q_nx, 'Q_implicit': q_ours_nx,
                             'Q_implicit_internal': info['modularity'],
                             'ARI_networkx': a_nx, 'ARI_implicit': a_us,
                             'NMI_networkx': n_nx, 'NMI_implicit': n_us,
                             'n_comm_networkx': len(comms),
                             'n_comm_implicit': int(len(np.unique(pred)))})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                print(f'  [{ds} {pct}% seed {seed}] Q nx={q_nx:.5f} ours={q_ours_nx:.5f} '
                      f'(internal {info["modularity"]:.5f}) | ARI nx={a_nx:.4f} ours={a_us:.4f} '
                      f'| n_comm nx={len(comms)} ours={rows[-1]["n_comm_implicit"]}', flush=True)
    d = pd.DataFrame(rows)
    if len(d):
        print(d.groupby(['dataset', 'pct_removed'])[
            ['Q_networkx', 'Q_implicit', 'ARI_networkx', 'ARI_implicit',
             'NMI_networkx', 'NMI_implicit', 'n_comm_networkx', 'n_comm_implicit']
        ].mean().round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets',
                    default='lego,newsgroups,mtg,recipes,coauthorship,protein,corporate')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--weighting', default='count', choices=['count', 'newman'],
                    help="count: shared items; newman: sum over shared items of 1/(d_j-1), "
                         "d_j after removal (output files get the prefix projection_newman_)")
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    datasets = [x.strip() for x in args.datasets.split(',')]
    seeds = list(range(42, 42 + args.seeds))
    OUT.mkdir(parents=True, exist_ok=True)
    pre = 'projection_newman' if args.weighting == 'newman' else 'projection'
    if args.validate:
        validate(datasets, seeds, OUT / (args.out or f'{pre}_validation.csv'), args.weighting)
    else:
        run(datasets, seeds, OUT / (args.out or f'{pre}_results.csv'), args.weighting)


if __name__ == '__main__':
    main()
