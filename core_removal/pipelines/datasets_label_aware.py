import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.datasets_fine_grid import CONFIG, SEEDS

RANKER = 'theme_entropy'
ORDER = ['protein', 'coauthorship', 'mtg', 'recipes', 'newsgroups']
COLS = ['ranker', 'pct_removed', 'n_removed', 'n_seeds', 'NMI_U', 'NMI_U_std',
        'ARI_U', 'ARI_U_std', 'lcc_frac', 'n_communities']


def plan_from_files(sweep_dir):
    """Return (baseline row, [(pct, n_removed), ...]) taken from the existing coarse and fine sweeps."""
    coarse = pd.read_csv(sweep_dir / 'results.csv')
    fine = pd.read_csv(sweep_dir / 'results_fine.csv')
    for name, d in (('results.csv', coarse), ('results_fine.csv', fine)):
        if d.groupby('pct_removed')['n_removed'].nunique().max() != 1:
            raise RuntimeError(f'{name}: n_removed differs between rankers')
        if 'n_seeds' in d and set(d['n_seeds'].unique()) != {len(SEEDS)}:
            raise RuntimeError(f'{name}: not {len(SEEDS)} seeds')
    base = coarse[coarse.pct_removed == 0].iloc[0]
    pts = (pd.concat([coarse, fine])[['pct_removed', 'n_removed']]
           .drop_duplicates('pct_removed').sort_values('pct_removed'))
    pts = pts[pts.pct_removed > 0]
    return base, list(zip(pts.pct_removed.astype(float), pts.n_removed.astype(int)))


def entropy_ranking(set_parts_df, part_list):
    """Items ordered by theme entropy over labelled sets, highest first (label-aware ranker)."""
    from core_removal.pipelines.core_removal_nmi import compute_theme_metrics
    labelled = set_parts_df[set_parts_df.top_theme_id >= 0]
    ent = compute_theme_metrics(labelled)[RANKER].reindex(part_list).fillna(0.0)
    n_pos = int((ent > 0).sum())
    print(f"  {RANKER}: {len(labelled)}/{len(set_parts_df)} labelled rows, "
          f"{n_pos}/{len(part_list)} items with entropy > 0, "
          f"max {ent.max():.3f}", flush=True)
    return ent.sort_values(ascending=False).index.tolist()


def run_dataset(ds):
    """Repeat the removal sweep with the theme-entropy ranker at the same removal points."""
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
    ranked = entropy_ranking(data['set_parts_df'], part_list)

    out_csv = sweep_dir / 'results_labelaware.csv'
    base_row = {c: base[c] for c in COLS if c in base}
    base_row['ranker'] = RANKER
    rows, perseed = [base_row], []
    for pct, n_remove in plan:
        if n_remove == 0 or n_remove >= len(part_list):
            continue
        t1 = time.time()
        removed = set(ranked[:n_remove])
        keep = [p for p in part_list if p not in removed]
        G = build_graph(set_list, keep, incidence)
        lcc = lcc_frac(G)
        per = []
        for s in SEEDS:
            _, nmi, ari, nc = evaluate_cell(
                G, set_list, labels,
                (lambda g, ss=s: DETECTORS['barber_lv'](g, seed=ss)))
            per.append((nmi, ari, nc))
            perseed.append({'ranker': RANKER, 'pct_removed': pct, 'n_removed': n_remove,
                            'seed': s, 'NMI_U': nmi, 'ARI_U': ari, 'lcc_frac': lcc,
                            'n_communities': nc})
        nmis, aris, ncs = zip(*per)
        std = lambda v: float(np.std(v, ddof=1))
        rows.append({'ranker': RANKER, 'pct_removed': pct, 'n_removed': n_remove,
                     'n_seeds': len(SEEDS),
                     'NMI_U': float(np.mean(nmis)), 'NMI_U_std': std(nmis),
                     'ARI_U': float(np.mean(aris)), 'ARI_U_std': std(aris),
                     'lcc_frac': lcc, 'n_communities': float(np.mean(ncs))})
        pd.DataFrame(rows)[COLS].to_csv(out_csv, index=False)
        pd.DataFrame(perseed).to_csv(sweep_dir / 'results_labelaware_perseed.csv',
                                     index=False)
        print(f"  [{ds}/{RANKER}] pct={pct:>4.1f} n={n_remove:>6d} "
              f"ARI={np.mean(aris):.3f}+-{std(aris):.3f}  ({time.time()-t1:.0f}s)",
              flush=True)
    print(f"  saved {out_csv} ({time.time()-t0:.0f}s total)", flush=True)


def main():
    only = sys.argv[1:] or ORDER
    for ds in only:
        run_dataset(ds)
    print("DATASETS-LABELAWARE-DONE", flush=True)


if __name__ == '__main__':
    main()
