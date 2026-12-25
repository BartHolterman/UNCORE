import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from utils.load_data import load_lego_bipartite
from core_removal.pipelines.core_removal_nmi import (
    build_graph, evaluate_cell, compute_part_rankers, lcc_frac,
    DETECTORS, METRICS)

PCTS = [3, 4, 6, 7, 8, 9, 15]
SEEDS = list(range(42, 47))
OUT = (ROOT / 'core_removal/output/lego_core_removal_filtered_lwcc_barber_lv'
       / 'results_fine.csv')


def main():
    t0 = time.time()
    data = load_lego_bipartite(exclude_nonbuilding=True, verbose=False)
    set_list, part_list = data['set_list'], data['part_list']
    incidence = data['incidence']
    labels = np.asarray(data['set_theme_labels'])
    print(f"filtered LEGO: {len(set_list)} sets / {len(part_list)} parts "
          f"({time.time()-t0:.0f}s)", flush=True)

    G_baseline = build_graph(set_list, part_list, incidence)
    print("computing rankers (exact betweenness included)...", flush=True)
    t1 = time.time()
    metric_df = compute_part_rankers(data['set_parts_df'], part_list, set_list,
                                     incidence, G_baseline)
    print(f"rankers done ({time.time()-t1:.0f}s)", flush=True)

    n_parts = len(metric_df)
    ranked = {m: metric_df[m].sort_values(ascending=False).index.tolist()
              for m in METRICS}

    rows = []
    for metric in METRICS:
        for pct in PCTS:
            t1 = time.time()
            n_remove = int(round(pct / 100.0 * n_parts))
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
                'metric': metric, 'pct_removed': float(pct),
                'n_removed': n_remove, 'n_parts_remaining': len(keep),
                'n_seeds': len(SEEDS),
                'NMI_U': float(np.mean(nmis)), 'NMI_U_std': std(nmis),
                'NMI_U_min': float(np.min(nmis)), 'NMI_U_max': float(np.max(nmis)),
                'ARI_U': float(np.mean(aris)), 'ARI_U_std': std(aris),
                'ARI_U_min': float(np.min(aris)), 'ARI_U_max': float(np.max(aris)),
                'lcc_frac': lcc, 'n_communities': float(np.mean(ncs)),
            })
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"[{metric:>14s}] pct={pct:>4.1f}  ARI={np.mean(aris):.3f}  "
                  f"NMI={np.mean(nmis):.3f}  ({time.time()-t1:.0f}s)", flush=True)

    print(f"saved {OUT} ({len(rows)} rows, {time.time()-t0:.0f}s total)")
    print("FINE-GRID-DONE", flush=True)


if __name__ == '__main__':
    main()
