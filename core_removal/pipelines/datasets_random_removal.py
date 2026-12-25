import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.datasets_fine_grid import CONFIG, SEEDS
from core_removal.pipelines.datasets_label_aware import plan_from_files, COLS

RANKER = 'random'
ORDER = ['protein', 'coauthorship', 'mtg', 'recipes', 'newsgroups']
RNG_OFFSET = 1000


def run_dataset(ds):
    """Random-removal control at the same removal points, with a different random order per seed."""
    from core_removal.pipelines.characterize_core import load
    from core_removal.pipelines.core_removal_nmi import (
        build_graph, evaluate_cell, lcc_frac, DETECTORS)

    sweep_dir = ROOT / CONFIG[ds][0]
    base, plan = plan_from_files(sweep_dir)
    t0 = time.time()
    data, _ = load(ds)
    set_list, part_list = data['set_list'], data['part_list']
    incidence = data['incidence']
    labels = np.asarray(data['set_theme_labels'])
    print(f"== {ds}: {len(set_list)} U / {len(part_list)} V, "
          f"{len(plan)} removal points, seeds {SEEDS[0]}..{SEEDS[-1]} "
          f"({time.time()-t0:.0f}s load)", flush=True)
    orders = {s: np.random.default_rng(RNG_OFFSET + s).permutation(len(part_list))
              for s in SEEDS}

    out_csv = sweep_dir / 'results_random.csv'
    base_row = {c: base[c] for c in COLS if c in base}
    base_row['ranker'] = RANKER
    rows, perseed = [base_row], []
    for pct, n_remove in plan:
        if n_remove == 0 or n_remove >= len(part_list):
            continue
        t1 = time.time()
        per = []
        for s in SEEDS:
            removed = set(part_list[i] for i in orders[s][:n_remove])
            keep = [p for p in part_list if p not in removed]
            G = build_graph(set_list, keep, incidence)
            lcc = lcc_frac(G)
            _, nmi, ari, nc = evaluate_cell(
                G, set_list, labels,
                (lambda g, ss=s: DETECTORS['barber_lv'](g, seed=ss)))
            per.append((nmi, ari, nc, lcc))
            perseed.append({'ranker': RANKER, 'pct_removed': pct, 'n_removed': n_remove,
                            'seed': s, 'NMI_U': nmi, 'ARI_U': ari, 'lcc_frac': lcc,
                            'n_communities': nc})
        nmis, aris, ncs, lccs = zip(*per)
        std = lambda v: float(np.std(v, ddof=1))
        rows.append({'ranker': RANKER, 'pct_removed': pct, 'n_removed': n_remove,
                     'n_seeds': len(SEEDS),
                     'NMI_U': float(np.mean(nmis)), 'NMI_U_std': std(nmis),
                     'ARI_U': float(np.mean(aris)), 'ARI_U_std': std(aris),
                     'lcc_frac': float(np.mean(lccs)), 'n_communities': float(np.mean(ncs))})
        pd.DataFrame(rows)[COLS].to_csv(out_csv, index=False)
        pd.DataFrame(perseed).to_csv(sweep_dir / 'results_random_perseed.csv', index=False)
        print(f"  [{ds}/{RANKER}] pct={pct:>4.1f} n={n_remove:>6d} "
              f"ARI={np.mean(aris):.3f}+-{std(aris):.3f}  "
              f"NMI={np.mean(nmis):.3f}+-{std(nmis):.3f}  ({time.time()-t1:.0f}s)",
              flush=True)
    print(f"  saved {out_csv} ({time.time()-t0:.0f}s total)", flush=True)


def main():
    only = sys.argv[1:] or ORDER
    for ds in only:
        run_dataset(ds)
    print("DATASETS-RANDOM-DONE", flush=True)


if __name__ == '__main__':
    main()
