import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from utils.load_data import load_lego_bipartite
from core_removal.pipelines.core_removal_nmi import build_graph, evaluate_cell, DETECTORS

PCTS = [0, 1, 2, 5, 10, 20, 30]
SEEDS = list(range(42, 47))
RNG_OFFSET = 1000
OUT_DIR = ROOT / 'core_removal/output/lego_core_removal_filtered_lwcc_barber_lv'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='random_results.csv')
    args = ap.parse_args()
    t0 = time.time()
    data = load_lego_bipartite(exclude_nonbuilding=True, verbose=False)
    set_list, part_list = data['set_list'], data['part_list']
    incidence = data['incidence']
    labels = np.asarray(data['set_theme_labels'])
    assert (len(set_list), len(part_list)) == (13934, 38620), 'not the filtered LEGO graph'
    print(f"filtered LEGO: {len(set_list)} sets / {len(part_list)} parts "
          f"({time.time()-t0:.0f}s)", flush=True)
    orders = {s: np.random.default_rng(RNG_OFFSET + s).permutation(len(part_list))
              for s in SEEDS}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for pct in PCTS:
        t1 = time.time()
        n_remove = int(round(pct / 100.0 * len(part_list)))
        aris = []
        for s in SEEDS:
            removed = set(part_list[i] for i in orders[s][:n_remove])
            keep = [p for p in part_list if p not in removed]
            G = build_graph(set_list, keep, incidence)
            _, _, ari, _ = evaluate_cell(
                G, set_list, labels,
                (lambda g, ss=s: DETECTORS['barber_lv'](g, seed=ss)))
            aris.append(ari)
        rows.append({'metric': 'random', 'pct_removed': float(pct),
                     'ARI_U': float(np.mean(aris)), 'ARI_U_std': float(np.std(aris, ddof=1)),
                     'ARI_U_min': float(np.min(aris)), 'ARI_U_max': float(np.max(aris)),
                     'n_seeds': len(SEEDS)})
        pd.DataFrame(rows).to_csv(OUT_DIR / args.out, index=False)
        print(f"pct={pct:>4.1f} remove={n_remove:>5d} ARI={np.mean(aris):.4f}"
              f"+-{np.std(aris, ddof=1):.4f} ({time.time()-t1:.0f}s)", flush=True)
    print(f"saved {OUT_DIR / args.out} ({time.time()-t0:.0f}s total)")
    print("LEGO-RANDOM-DONE", flush=True)


if __name__ == '__main__':
    main()
