import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from utils.load_data import load_lego_bipartite
from core_removal.pipelines.core_removal_nmi import (
    build_graph, evaluate_cell, compute_theme_metrics, lcc_frac, DETECTORS)

PCTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 95]
SEEDS = list(range(42, 47))
OUT_DIR = ROOT / 'core_removal/output/lego_core_removal_filtered_lwcc_barber_lv'
OUT = OUT_DIR / 'results_degree_perseed.csv'


def main():
    t0 = time.time()
    data = load_lego_bipartite(exclude_nonbuilding=True, verbose=False)
    set_list, part_list = data['set_list'], data['part_list']
    incidence = data['incidence']
    labels = np.asarray(data['set_theme_labels'])
    print(f"filtered LEGO: {len(set_list)} sets / {len(part_list)} parts "
          f"({time.time()-t0:.0f}s)", flush=True)

    metric_df = compute_theme_metrics(data['set_parts_df'])
    metric_df = metric_df.loc[metric_df.index.intersection(part_list)]
    n_parts = len(metric_df)
    ranked = metric_df['degree'].sort_values(ascending=False).index.tolist()
    print(f"ranked {n_parts} parts by degree", flush=True)

    rows = []
    for pct in PCTS:
        t1 = time.time()
        n_remove = int(round(pct / 100.0 * n_parts))
        removed = set(ranked[:n_remove])
        keep = [p for p in part_list if p not in removed]
        G = build_graph(set_list, keep, incidence)
        lcc = lcc_frac(G)
        n_sets_isolated = sum(1 for i in range(len(set_list)) if G.degree(('u', i)) == 0)
        n_parts_isolated = sum(1 for j in range(len(keep)) if G.degree(('v', j)) == 0)
        for s in SEEDS:
            mapping, nmi, ari, nc = evaluate_cell(
                G, set_list, labels,
                (lambda g, ss=s: DETECTORS['barber_lv'](g, seed=ss)))
            sizes = Counter(mapping.values())
            n_single = sum(1 for v in sizes.values() if v == 1)
            set_comms = Counter(cid for (kind, _), cid in mapping.items() if kind == 'u')
            n_set_single = sum(1 for cid, v in set_comms.items() if v == 1)
            rows.append({
                'metric': 'degree', 'pct_removed': float(pct), 'seed': s,
                'n_removed': n_remove, 'n_parts_remaining': len(keep),
                'n_sets': len(set_list), 'n_sets_isolated': n_sets_isolated,
                'n_parts_isolated': n_parts_isolated, 'lcc_frac': lcc,
                'NMI_U': nmi, 'ARI_U': ari, 'n_communities': nc,
                'n_singleton_communities': n_single,
                'n_communities_single_set': n_set_single,
            })
        pd.DataFrame(rows).to_csv(OUT, index=False)
        sub = pd.DataFrame(rows[-len(SEEDS):])
        print(f"pct={pct:>4.1f} remove={n_remove:>5d} sets_isolated={n_sets_isolated:>5d} "
              f"NMI={sub.NMI_U.mean():.4f} ARI={sub.ARI_U.mean():.4f} "
              f"n_comm={sub.n_communities.mean():.1f}+-{sub.n_communities.std(ddof=1):.1f} "
              f"singletons={sub.n_singleton_communities.mean():.1f} LCC={lcc:.3f} "
              f"({time.time()-t1:.0f}s)", flush=True)

    print(f"saved {OUT} ({len(rows)} rows, {time.time()-t0:.0f}s total)")
    print("PERSEED-DONE", flush=True)


if __name__ == '__main__':
    main()
