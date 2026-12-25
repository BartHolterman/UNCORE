import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.characterize_core import load
from core_removal.pipelines.core_removal_nmi import (
    build_graph, evaluate_cell, compute_part_rankers, DETECTORS)
from core_removal.pipelines.null_baseline import rewire_bipartite
from community_detection.methods import barber_modularity

OUT = ROOT / 'core_removal' / 'output' / 'qb_sweep'


def residual_incidence(inc, keepset):
    return {s: {p for p in ps if p in keepset} for s, ps in inc.items()}


def q_config(set_list, keep, res_inc, base_detector, config_reps, seed0):
    """Barber modularity of detected partitions on config_reps degree-preserving rewirings of the residual graph."""
    qs = []
    for c in range(config_reps):
        inc_r, _, _ = rewire_bipartite(res_inc, np.random.default_rng(seed0 + c))
        Gr = build_graph(set_list, keep, inc_r)
        mpr = base_detector(Gr, seed=1000 + c)
        qs.append(barber_modularity(Gr, mpr))
    return qs


def run(dataset, pcts, seeds, config_reps):
    """Per ranker and removal %, record ARI/NMI, Barber Q_B and abs_Q = Q_B minus the rewired-null Q."""
    data, _ = load(dataset, exclude_nonbuilding=(dataset == 'lego'))
    inc, set_list, part_list = data['incidence'], data['set_list'], data['part_list']
    labels = np.asarray(data['set_theme_labels'])
    n_parts = len(part_list)
    seed_list = list(range(42, 42 + seeds))

    G_base = build_graph(set_list, part_list, inc)
    print(f"[{dataset}] computing rankers...", flush=True)
    t0 = time.time()
    metric_df = compute_part_rankers(data['set_parts_df'], part_list, set_list, inc, G_base)
    rankers = [c for c in metric_df.columns if metric_df[c].notna().any()]
    ranked = {m: metric_df[m].sort_values(ascending=False).index.tolist() for m in rankers}
    print(f"[{dataset}] rankers {rankers} in {time.time()-t0:.0f}s", flush=True)

    base_det = DETECTORS['barber_lv']
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def eval_cell(keep, ranker, pct, n_removed):
        res_inc = residual_incidence(inc, set(keep))
        G = build_graph(set_list, keep, inc)
        aris, nmis, qbs = [], [], []
        for s in seed_list:
            mp, nmi, ari, nc = evaluate_cell(G, set_list, labels,
                                             (lambda g, ss=s: base_det(g, seed=ss)))
            aris.append(ari); nmis.append(nmi); qbs.append(barber_modularity(G, mp))
        qcs = q_config(set_list, keep, res_inc, base_det, config_reps, 7000 + int(pct * 10))
        row = {'dataset': dataset, 'ranker': ranker, 'pct_removed': pct, 'n_removed': n_removed,
               'ARI': float(np.mean(aris)), 'ARI_std': float(np.std(aris)),
               'NMI': float(np.mean(nmis)), 'Q_B': float(np.mean(qbs)),
               'Q_B_std': float(np.std(qbs)), 'Q_config': float(np.mean(qcs)),
               'Q_config_std': float(np.std(qcs)),
               'abs_Q': float(np.mean(qbs) - np.mean(qcs)),
               'n_seeds': seeds, 'n_config': config_reps}
        rows.append(row)
        print(f"  [{dataset} {ranker:>12s} {pct:>4}%] ARI={row['ARI']:.3f} Q_B={row['Q_B']:.3f} "
              f"Q_cfg={row['Q_config']:.3f} absQ={row['abs_Q']:+.3f}", flush=True)

    t0 = time.time()
    eval_cell(part_list, 'baseline', 0.0, 0)
    print(f"[{dataset}] baseline in {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f'{dataset}.csv', index=False)

    for pct in [p for p in pcts if p > 0]:
        n_remove = int(round(pct / 100.0 * n_parts))
        for ranker in rankers:
            removed = set(ranked[ranker][:n_remove])
            keep = [p for p in part_list if p not in removed]
            eval_cell(keep, ranker, pct, n_remove)
            pd.DataFrame(rows).to_csv(OUT / f'{dataset}.csv', index=False)
    print(f"[{dataset}] DONE -> {OUT / (dataset + '.csv')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--pcts', default='0,0.5,1,2,5,10')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--config-reps', type=int, default=5)
    args = ap.parse_args()
    pcts = [float(x) for x in args.pcts.split(',')]
    run(args.dataset, pcts, args.seeds, args.config_reps)


if __name__ == '__main__':
    main()
