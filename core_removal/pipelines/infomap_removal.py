import argparse
import sys
import time
from pathlib import Path

import numpy as np
from infomap import Infomap
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent.parent
EXPORT = ROOT / 'core_removal' / 'output' / 'sbm_export'
OUT = ROOT / 'core_removal' / 'output' / 'sbm_headtohead'


def infomap_partition(edges, nS, nP, keep_mask, seed, trials):
    """Run two-level bipartite Infomap on edges to kept parts; return a module id per set (-1 if absent)."""
    kp = np.where(keep_mask)[0]
    remap = -np.ones(nP, dtype=np.int64); remap[kp] = np.arange(kp.size)
    em = keep_mask[edges[:, 1]]
    e = edges[em]
    im = Infomap(silent=True, two_level=True, num_trials=trials, seed=seed)
    im.bipartite_start_id = nS
    part_nodes = (nS + remap[e[:, 1]]).astype(int)
    im.add_links(list(zip(e[:, 0].astype(int).tolist(), part_nodes.tolist())))
    im.run()
    mods = im.get_modules()
    return np.array([mods.get(i, -1) for i in range(nS)])


def run(dataset, pcts, seed, trials):
    """For each pct, remove the top-degree parts and score the Infomap set partition (ARI/NMI) against labels."""
    d = np.load(EXPORT / f'{dataset}.npz')
    edges, nS, nP = d['edges'], int(d['n_sets']), int(d['n_parts'])
    labels = d['set_labels'].astype(np.int64); mask = labels >= 0
    deg = np.bincount(edges[:, 1], minlength=nP)
    order = np.argsort(-deg)
    rows = []
    for pct in pcts:
        n_rm = int(round(pct / 100.0 * nP))
        keep = np.ones(nP, dtype=bool)
        if n_rm:
            keep[order[:n_rm]] = False
        t0 = time.time()
        set_mod = infomap_partition(edges, nS, nP, keep, seed, trials)
        ari = adjusted_rand_score(labels[mask], set_mod[mask])
        nmi = normalized_mutual_info_score(labels[mask], set_mod[mask])
        nc = len(set(set_mod.tolist()))
        rows.append({'dataset': dataset, 'pct_removed': pct, 'n_removed': n_rm,
                     'ARI': float(ari), 'NMI': float(nmi), 'n_modules': nc})
        print(f"  {dataset} pct={pct:>4}: ARI={ari:.4f} NMI={nmi:.4f} modules={nc} "
              f"({time.time()-t0:.0f}s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='lego,recipes,corporate')
    ap.add_argument('--pcts', default='0,2,5,10')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--out', default='infomap_results.csv')
    args = ap.parse_args()
    pcts = [float(x) for x in args.pcts.split(',')]
    OUT.mkdir(parents=True, exist_ok=True)
    import csv
    all_rows = []
    for ds in [x.strip() for x in args.datasets.split(',')]:
        print(f"=== {ds} (Infomap, flow) ===", flush=True)
        all_rows += run(ds, pcts, args.seed, args.trials)
        with open(OUT / args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader(); w.writerows(all_rows)
    print(f"\nsaved {OUT / args.out}")
    for ds in dict.fromkeys(r['dataset'] for r in all_rows):
        rs = [r for r in all_rows if r['dataset'] == ds]
        base = next((r['ARI'] for r in rs if r['pct_removed'] == 0), None)
        if base is None:
            continue
        best = max(r['ARI'] for r in rs if r['pct_removed'] > 0)
        print(f"  {ds}: baseline ARI={base:.3f} best-removal ARI={best:.3f} "
              f"benefit={best-base:+.3f} ({'HELPS' if best-base>0.01 else 'no help'})")


if __name__ == '__main__':
    main()
