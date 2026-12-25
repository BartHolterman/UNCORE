import argparse
import csv
import time
from pathlib import Path

import numpy as np
import graph_tool.all as gt
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent.parent
EXPORT = ROOT / 'core_removal' / 'output' / 'sbm_export'
OUT = ROOT / 'core_removal' / 'output' / 'sbm_headtohead'
FIELDS = ['dataset', 'model', 'pct_removed', 'n_removed', 'seed', 'constraint',
          'level', 'n_levels', 'ARI', 'NMI', 'n_blocks_sets', 'n_blocks_total',
          'description_length', 'seconds', 'n_sets', 'n_parts_kept', 'n_edges_kept']


def build_graph(edges, n_sets, keep_mask):
    """graph-tool graph of sets (ids 0..n_sets-1) and kept parts; return (graph, side property map, n_edges)."""
    keep = np.where(keep_mask)[0]
    remap = -np.ones(keep_mask.size, dtype=np.int64)
    remap[keep] = np.arange(keep.size)
    e = edges[keep_mask[edges[:, 1]]]
    N = n_sets + keep.size
    g = gt.Graph(directed=False)
    g.add_vertex(N)
    g.add_edge_list(np.column_stack([e[:, 0].astype(np.int64), n_sets + remap[e[:, 1]]]))
    ptype = g.new_vp('int')
    ptype.a[:n_sets] = 0
    ptype.a[n_sets:] = 1
    return g, ptype, len(e)


def level_membership(bs, level):
    """Block of every vertex at the given level of a nested SBM hierarchy."""
    m = np.asarray(bs[0])
    for k in range(1, level + 1):
        m = np.asarray(bs[k])[m]
    return m


def fit(g, ptype, model, seed):
    """Fit a flat (DC or non-DC) or nested DC SBM with the two sides in separate blocks.
    Returns (block array per level, constraint kwarg used, description length).
    """
    gt.seed_rng(seed)
    np.random.seed(seed)
    deg_corr = model != 'flat_nodc'
    last = None
    for kw in ('pclabel', 'clabel'):
        try:
            sa = {kw: ptype, 'deg_corr': deg_corr}
            if model == 'nested_dc':
                state = gt.minimize_nested_blockmodel_dl(g, state_args=sa)
                bs = state.get_bs()
                levels = [level_membership(bs, l) for l in range(len(bs))]
            else:
                state = gt.minimize_blockmodel_dl(g, state_args=sa)
                levels = [np.asarray(state.get_blocks().a).copy()]
            return levels, kw, float(state.entropy())
        except Exception as ex:
            last = ex
    raise last


def run(dataset, models, pcts, seeds, out_csv):
    """SBM ARI/NMI after top-degree removal per model, seed and level; appends to out_csv, skipping done cells."""
    d = np.load(EXPORT / f'{dataset}.npz')
    edges, nS, nP = d['edges'], int(d['n_sets']), int(d['n_parts'])
    labels = d['set_labels'].astype(np.int64)
    mask = labels >= 0
    deg = np.bincount(edges[:, 1], minlength=nP)
    order = np.argsort(-deg, kind='stable')
    print(f'[{dataset}] sets={nS:,} parts={nP:,} edges={len(edges):,} '
          f'labelled={int(mask.sum()):,}', flush=True)

    done = set()
    if out_csv.exists():
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                done.add((r['dataset'], r['model'], float(r['pct_removed']), int(r['seed'])))
    new_file = not out_csv.exists()
    with open(out_csv, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for pct in pcts:
            n_rm = int(round(pct / 100.0 * nP))
            keep = np.ones(nP, dtype=bool)
            if n_rm:
                keep[order[:n_rm]] = False
            for model in models:
                for s in seeds:
                    if (dataset, model, float(pct), s) in done:
                        continue
                    t0 = time.time()
                    g, ptype, nE = build_graph(edges, nS, keep)
                    levels, kw, dl = fit(g, ptype, model, s)
                    secs = time.time() - t0
                    for l, m in enumerate(levels):
                        sb = m[:nS]
                        row = dict(dataset=dataset, model=model, pct_removed=float(pct),
                                   n_removed=n_rm, seed=s, constraint=kw, level=l,
                                   n_levels=len(levels),
                                   ARI=float(adjusted_rand_score(labels[mask], sb[mask])),
                                   NMI=float(normalized_mutual_info_score(labels[mask], sb[mask])),
                                   n_blocks_sets=int(len(set(sb.tolist()))),
                                   n_blocks_total=int(len(set(m.tolist()))),
                                   description_length=dl, seconds=round(secs, 1),
                                   n_sets=nS, n_parts_kept=int(keep.sum()), n_edges_kept=nE)
                        w.writerow(row)
                    f.flush()
                    l0 = levels[0][:nS]
                    print(f'  [{dataset} {model:<9s} {pct:>4g}% seed={s}] {kw}: '
                          f'ARI(level0)={adjusted_rand_score(labels[mask], l0[mask]):.4f} '
                          f'blocks(sets)={len(set(l0.tolist()))} levels={len(levels)} '
                          f'DL={dl:.0f} ({secs:.0f}s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='lego')
    ap.add_argument('--models', default='flat_dc,flat_nodc,nested_dc')
    ap.add_argument('--pcts', default='0,5')
    ap.add_argument('--seeds', default='42,43,44')
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--out', default='sbm_variants.csv')
    args = ap.parse_args()
    gt.openmp_set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / args.out
    for ds in [x.strip() for x in args.datasets.split(',')]:
        run(ds, [m.strip() for m in args.models.split(',')],
            [float(x) for x in args.pcts.split(',')],
            [int(x) for x in args.seeds.split(',')], out_csv)
    print('SBM-VARIANTS-DONE', flush=True)


if __name__ == '__main__':
    main()
