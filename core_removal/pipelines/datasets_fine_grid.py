import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

PCTS = [3, 4, 6, 7, 8, 9, 15]
SEEDS = list(range(42, 47))
RANKERS = ['degree', 'k_shell', 'peer_ratio', 'nestedness', 'betweenness']
CONFIG = {
    'mtg': ('mtg/output/mtg_core_removal_set_barber_lv', 0),
    'newsgroups': ('newsgroups/output/ng_core_removal_barber_lv', 200),
    'recipes': ('recipes/output/recipes_core_removal_barber_lv', 300),
    'coauthorship': ('coauthorship/output/coauth_core_removal_barber_lv', 300),
    'protein': ('protein/output/protein_core_removal_barber_lv', 300),
}


def run_dataset(ds):
    """Evaluate the label-free rankers at the extra removal levels PCTS; writes results_fine.csv."""
    from core_removal.pipelines.characterize_core import load
    from core_removal.pipelines.core_removal_nmi import (
        build_graph, evaluate_cell, compute_part_rankers, lcc_frac, DETECTORS)

    sweep_dir, pivots = CONFIG[ds]
    os.environ['BETW_PIVOTS'] = str(pivots)
    t0 = time.time()
    data, _ = load(ds)
    set_list, part_list = data['set_list'], data['part_list']
    incidence = data['incidence']
    labels = np.asarray(data['set_theme_labels'])
    print(f"== {ds}: {len(set_list)} U / {len(part_list)} V, pivots={pivots} "
          f"({time.time()-t0:.0f}s load)", flush=True)

    G_baseline = build_graph(set_list, part_list, incidence)
    t1 = time.time()
    metric_df = compute_part_rankers(data['set_parts_df'], part_list, set_list,
                                     incidence, G_baseline)
    print(f"  rankers done ({time.time()-t1:.0f}s)", flush=True)

    n_parts = len(metric_df)
    ranked = {m: metric_df[m].sort_values(ascending=False).index.tolist()
              for m in RANKERS}

    out_csv = ROOT / sweep_dir / 'results_fine.csv'
    rows = []
    for metric in RANKERS:
        for pct in PCTS:
            t1 = time.time()
            n_remove = int(round(pct / 100.0 * n_parts))
            if n_remove == 0 or n_remove >= len(part_list):
                continue
            removed = set(ranked[metric][:n_remove])
            keep = [p for p in part_list if p not in removed]
            G = build_graph(set_list, keep, incidence)
            lcc = lcc_frac(G)
            per = []
            for s in SEEDS:
                _, nmi, ari, nc = evaluate_cell(
                    G, set_list, labels,
                    (lambda g, ss=s: DETECTORS['barber_lv'](g, seed=ss)))
                per.append((nmi, ari, nc))
            nmis, aris, ncs = zip(*per)
            std = lambda v: float(np.std(v, ddof=1))
            rows.append({
                'ranker': metric, 'pct_removed': float(pct),
                'n_removed': n_remove, 'n_seeds': len(SEEDS),
                'NMI_U': float(np.mean(nmis)), 'NMI_U_std': std(nmis),
                'ARI_U': float(np.mean(aris)), 'ARI_U_std': std(aris),
                'lcc_frac': lcc, 'n_communities': float(np.mean(ncs)),
            })
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"  [{ds}/{metric:>12s}] pct={pct:>4.1f}  "
                  f"ARI={np.mean(aris):.3f}  ({time.time()-t1:.0f}s)",
                  flush=True)
    print(f"  saved {out_csv}", flush=True)


def main():
    only = sys.argv[1:] or list(CONFIG)
    for ds in only:
        run_dataset(ds)
    print("DATASETS-FINE-DONE", flush=True)


if __name__ == '__main__':
    main()
