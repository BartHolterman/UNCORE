import argparse
import os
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
    build_graph, evaluate_cell, compute_part_rankers, compute_theme_metrics,
    lcc_frac, DETECTORS)
from core_removal.pipelines.null_baseline import rewire_bipartite
from community_detection.methods.bipartide_cd.barber import barber_modularity

OUT = ROOT / 'core_removal' / 'output' / 'cutoff'
DEFAULT_PCTS = '0,0.5,1,2,3,4,5,6,7,8,9,10,12,15,20'
LABEL_FREE = ['degree', 'k_shell', 'peer_ratio', 'nestedness', 'betweenness']
BETW_PIVOTS = {'lego': 0, 'mtg': 0, 'newsgroups': 200, 'recipes': 300,
               'coauthorship': 300, 'protein': 300, 'corporate': 300}
EXPECTED_SIZES = {'lego': (13934, 38620)}


def residual_incidence(inc, keepset):
    return {s: {p for p in ps if p in keepset} for s, ps in inc.items()}


def rank_items(data, part_list, set_list, inc, G_base, rankers, dataset):
    """Map each ranker to its items ordered most-core first; non-degree rankings are cached to CSV."""
    if rankers == ['degree']:
        df = compute_theme_metrics(data['set_parts_df'])
        df = df.loc[df.index.intersection(part_list)]
        return {'degree': df['degree'].sort_values(ascending=False).index.tolist()}
    cache = OUT / f'{dataset}_rankings.csv'
    if cache.exists():
        back = {str(p): p for p in part_list}
        cdf = pd.read_csv(cache, dtype={'item': str})
        ranked = {r: [back[i] for i in s.sort_values('rank')['item']]
                  for r, s in cdf.groupby('ranker')}
        print(f'[{dataset}] rankings loaded from {cache.name}', flush=True)
    else:
        if 'BETW_PIVOTS' not in os.environ:
            os.environ['BETW_PIVOTS'] = str(BETW_PIVOTS.get(dataset, 300))
        mdf = compute_part_rankers(data['set_parts_df'], part_list, set_list, inc, G_base)
        ranked = {r: mdf[r].sort_values(ascending=False).index.tolist()
                  for r in LABEL_FREE if r in mdf.columns}
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{'ranker': r, 'rank': i, 'item': str(p)}
                      for r, lst in ranked.items() for i, p in enumerate(lst)]
                     ).to_csv(cache, index=False)
        print(f'[{dataset}] rankings cached to {cache.name}', flush=True)
    missing = [r for r in rankers if r not in ranked]
    if missing:
        raise SystemExit(f'rankers not available: {missing}')
    return {r: ranked[r] for r in rankers}


def run(dataset, rankers, pcts, seeds, config_reps, tag='', label=None):
    """Removal sweep per ranker/pct: ARI, NMI, Q_B and abs_Q (Q_B minus rewired config-model Q).
    Resumes from an existing output CSV."""
    if label:
        if dataset == 'mtg':
            from utils.load_mtg import load_mtg_bipartite
            data = load_mtg_bipartite(label=label, verbose=False)
        else:
            from core_removal.pipelines.label_support import load_with_label
            data, lab, _ = load_with_label(dataset, label)
            data = dict(data); data['set_theme_labels'] = lab
        dataset = f'{dataset}_{label}'
    else:
        data, _ = load(dataset, exclude_nonbuilding=(dataset == 'lego'))
    inc, set_list, part_list = data['incidence'], data['set_list'], data['part_list']
    labels = np.asarray(data['set_theme_labels'])
    n_parts = len(part_list)
    n_edges = sum(len(ps) for ps in inc.values())
    print(f'[{dataset}] {len(set_list):,} objects / {n_parts:,} items / '
          f'{n_edges:,} edges', flush=True)
    if dataset in EXPECTED_SIZES and (len(set_list), n_parts) != EXPECTED_SIZES[dataset]:
        raise SystemExit(f'[{dataset}] unexpected graph size -- wrong filter?')

    seed_list = list(range(42, 42 + seeds))
    det = DETECTORS['barber_lv']
    G_base = build_graph(set_list, part_list, inc)

    t0 = time.time()
    ranked = rank_items(data, part_list, set_list, inc, G_base, rankers, dataset)
    print(f'[{dataset}] ranked {list(ranked)} in {time.time()-t0:.0f}s', flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / (f'{dataset}__{tag}.csv' if tag else f'{dataset}.csv')
    rows = pd.read_csv(out_csv).to_dict('records') if out_csv.exists() else []
    done = {(r['ranker'], float(r['pct_removed'])) for r in rows}

    def eval_cell(keep, ranker, pct):
        t1 = time.time()
        keepset = set(keep)
        G = build_graph(set_list, keep, inc)
        aris, nmis, ncs, qbs = [], [], [], []
        for s in seed_list:
            mp, nmi, ari, nc = evaluate_cell(G, set_list, labels,
                                             (lambda g, ss=s: det(g, seed=ss)))
            aris.append(ari); nmis.append(nmi); ncs.append(nc)
            qbs.append(barber_modularity(G, mp))
        lcc = lcc_frac(G)
        res_inc = residual_incidence(inc, keepset)
        qcs = []
        for c in range(config_reps):
            inc_r, _, _ = rewire_bipartite(res_inc, np.random.default_rng(7000 + int(pct * 10) + c))
            Gr = build_graph(set_list, keep, inc_r)
            mpr = det(Gr, seed=1000 + c)
            qcs.append(barber_modularity(Gr, mpr))
        row = {'dataset': dataset, 'ranker': ranker, 'pct_removed': float(pct),
               'n_removed': n_parts - len(keep), 'n_remaining': len(keep),
               'ARI': float(np.mean(aris)), 'ARI_std': float(np.std(aris, ddof=1)) if seeds > 1 else 0.0,
               'NMI': float(np.mean(nmis)),
               'n_comm': float(np.mean(ncs)), 'lcc_frac': float(lcc),
               'Q_B': float(np.mean(qbs)), 'Q_B_std': float(np.std(qbs, ddof=1)) if seeds > 1 else 0.0,
               'Q_config': float(np.mean(qcs)),
               'Q_config_std': float(np.std(qcs, ddof=1)) if config_reps > 1 else 0.0,
               'abs_Q': float(np.mean(qbs) - np.mean(qcs)),
               'n_seeds': seeds, 'n_config': config_reps,
               'cell_seconds': round(time.time() - t1, 1)}
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f'  [{dataset} {ranker:>12s} {pct:>5}%] ARI={row["ARI"]:.3f} '
              f'n_comm={row["n_comm"]:.0f} lcc={lcc:.3f} Q_B={row["Q_B"]:.3f} '
              f'Q_cfg={row["Q_config"]:.3f} absQ={row["abs_Q"]:+.3f} '
              f'({row["cell_seconds"]:.0f}s)', flush=True)

    if ('baseline', 0.0) not in done:
        eval_cell(list(part_list), 'baseline', 0.0)
    for ranker in rankers:
        for pct in pcts:
            if pct <= 0 or (ranker, float(pct)) in done:
                continue
            n_remove = int(round(pct / 100.0 * n_parts))
            if n_remove == 0 or n_remove >= n_parts:
                continue
            removed = set(ranked[ranker][:n_remove])
            keep = [p for p in part_list if p not in removed]
            eval_cell(keep, ranker, pct)
    print(f'[{dataset}] DONE -> {out_csv}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--rankers', default='degree',
                    help="'degree' (default), 'all' (five label-free), or a comma list")
    ap.add_argument('--pcts', default=DEFAULT_PCTS)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--config-reps', type=int, default=5)
    ap.add_argument('--label', default=None,
                    help='evaluate against an alternative label of the same graph '
                         '(mtg: set | color; others: label_support.SIBLINGS, e.g. lego '
                         'decade); writes <dataset>_<label>.csv')
    ap.add_argument('--tag', default='',
                    help='write to <dataset>__<tag>.csv (parallel per-ranker runs)')
    args = ap.parse_args()
    rankers = LABEL_FREE if args.rankers == 'all' else args.rankers.split(',')
    pcts = [float(x) for x in args.pcts.split(',')]
    run(args.dataset, rankers, pcts, args.seeds, args.config_reps, args.tag,
        label=args.label)


if __name__ == '__main__':
    main()
