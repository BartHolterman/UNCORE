import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_newsgroups import load_newsgroups_bipartite, DEFAULT_MIN_DF
from core_removal.pipelines.core_removal_nmi import (
    build_graph, lcc_frac, evaluate_cell, compute_part_rankers,
    REMOVAL_PERCENTAGES, DETECTORS,
)
from core_removal.pipelines.null_baseline import rewire_bipartite

RANKERS = ['degree', 'k_shell', 'peer_ratio', 'nestedness', 'betweenness']
DEFAULT_REPS = 5
DEFAULT_PIVOTS = 200


def output_dir(method):
    base = SCRIPT_DIR.parent / 'output' / 'ng_core_removal'
    return base if method == 'plain' else base.with_name(f'{base.name}_{method}')


def removal_plan(n_parts):
    """Map each removal percentage to a part count, as (pct, n) pairs; skips counts that are 0, all parts, or repeats."""
    plan, seen = [], set()
    for pct in REMOVAL_PERCENTAGES:
        n = int(round(pct / 100.0 * n_parts))
        if pct > 0 and (n == 0 or n >= n_parts or n in seen):
            continue
        seen.add(n)
        plan.append((pct, n))
    return plan


def _seeded(base_detector, s):
    return lambda G: base_detector(G, seed=s)


def sweep(data, plan, base_detector, tag='real', seeds=(42,)):
    """For every ranker, remove its top-ranked parts at each plan step and rerun community detection on the sets.
    Returns one row per (ranker, pct, seed) with NMI/ARI of the sets vs. their labels, LCC fraction and community count."""
    set_list, part_list = data['set_list'], data['part_list']
    incidence, stl = data['incidence'], data['set_theme_labels']

    t0 = time.time()
    G_base = build_graph(set_list, part_list, incidence)
    metric_df = compute_part_rankers(data['set_parts_df'], part_list,
                                     set_list, incidence, G_base)
    ranked = {m: metric_df[m].sort_values(ascending=False).index.tolist()
              for m in RANKERS}

    rows = []

    def eval_cell(G, ranker, pct, n_removed):
        lcc = lcc_frac(G)
        for s in seeds:
            _, nmi, ari, nc = evaluate_cell(G, set_list, stl, _seeded(base_detector, s))
            rows.append({'ranker': ranker, 'pct_removed': float(pct),
                         'n_removed': n_removed, 'seed': s, 'NMI_U': nmi,
                         'ARI_U': ari, 'lcc_frac': lcc, 'n_communities': nc})

    lcc_base = lcc_frac(G_base)
    for s in seeds:
        _, nmi, ari, nc = evaluate_cell(G_base, set_list, stl, _seeded(base_detector, s))
        for m in RANKERS:
            rows.append({'ranker': m, 'pct_removed': 0.0, 'n_removed': 0, 'seed': s,
                         'NMI_U': nmi, 'ARI_U': ari, 'lcc_frac': lcc_base,
                         'n_communities': nc})
    base_mean = float(np.mean([r['ARI_U'] for r in rows
                               if r['pct_removed'] == 0 and r['ranker'] == RANKERS[0]]))
    print(f'  [{tag}] baseline ARI={base_mean:.4f} (mean/{len(seeds)} seeds) '
          f'LCC={lcc_base:.3f} ({time.time()-t0:.0f}s)', flush=True)

    for m in RANKERS:
        for pct, n_remove in plan:
            if n_remove == 0:
                continue
            removed = set(ranked[m][:n_remove])
            keep = [p for p in part_list if p not in removed]
            eval_cell(build_graph(set_list, keep, incidence), m, pct, n_remove)
        last = plan[-1][0]
        bm = np.mean([r['ARI_U'] for r in rows if r['ranker'] == m and r['pct_removed'] == 0])
        lm = np.mean([r['ARI_U'] for r in rows if r['ranker'] == m and r['pct_removed'] == last])
        print(f'  [{tag}] {m:>12s} dARI@{last:.0f}%={lm-bm:+.4f}', flush=True)
    return rows


def aggregate_seeds(df):
    """Collapse detector seeds into mean/std/min/max per (ranker, pct_removed)."""
    out = []
    for (rk, pct), sub in df.groupby(['ranker', 'pct_removed']):
        row = {'ranker': rk, 'pct_removed': pct,
               'n_removed': int(sub['n_removed'].iloc[0]), 'n_seeds': len(sub)}
        for col in ['NMI_U', 'ARI_U', 'lcc_frac', 'n_communities']:
            v = sub[col].dropna().values
            row[col] = float(np.mean(v))
            row[f'{col}_std'] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            row[f'{col}_min'] = float(np.min(v))
            row[f'{col}_max'] = float(np.max(v))
        out.append(row)
    return pd.DataFrame(out).sort_values(['ranker', 'pct_removed'])


def build_null_set_parts(set_parts_df_orig, new_incidence):
    """Rebuild the set-part edge table from a rewired incidence, keeping each set's original theme labels."""
    meta = (set_parts_df_orig.drop_duplicates('set_num')
            [['set_num', 'top_theme_id', 'top_theme_name']])
    rows = [(s, p) for s, parts in new_incidence.items() for p in parts]
    edges = pd.DataFrame(rows, columns=['set_num', 'part_num'])
    return edges.merge(meta, on='set_num', how='left')


def aggregate(df):
    """Summarise the null rewirings: mean, std and 5th/95th percentiles per (ranker, pct_removed)."""
    out = []
    for (rk, pct), sub in df.groupby(['ranker', 'pct_removed']):
        row = {'ranker': rk, 'pct_removed': pct, 'n_reps': len(sub)}
        for col in ['NMI_U', 'ARI_U', 'lcc_frac', 'n_communities']:
            v = sub[col].dropna().values
            if len(v) == 0:
                continue
            row[f'{col}_mean'] = float(np.mean(v))
            row[f'{col}_std'] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            row[f'{col}_p5'] = float(np.quantile(v, 0.05))
            row[f'{col}_p95'] = float(np.quantile(v, 0.95))
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=sorted(DETECTORS), default='barber_lv')
    ap.add_argument('--min-df', type=int, default=DEFAULT_MIN_DF)
    ap.add_argument('--reps', type=int, default=DEFAULT_REPS,
                    help='config-model null rewirings (default 5; 0 = skip null)')
    ap.add_argument('--detector-seeds', type=int, default=5,
                    help='detector seeds for the real sweep error band (default 5)')
    ap.add_argument('--pivots', type=int, default=DEFAULT_PIVOTS,
                    help='sampled-betweenness pivot sources (default 200)')
    ap.add_argument('--subsample', type=int, default=None,
                    help='docs per topic (stratified) for fast iteration; default all')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    os.environ['BETW_PIVOTS'] = str(args.pivots)
    base_detector = DETECTORS[args.method]
    OUT = output_dir(args.method)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"20NG core-removal: detector={args.method} min_df={args.min_df} "
          f"reps={args.reps} detector_seeds={args.detector_seeds} betw_pivots={args.pivots} -> {OUT}/", flush=True)

    data = load_newsgroups_bipartite(min_df=args.min_df, subsample=args.subsample,
                                     seed=args.seed, verbose=True)
    plan = removal_plan(len(data['part_list']))

    real_seeds = list(range(args.seed, args.seed + args.detector_seeds))
    print(f'\n=== REAL sweep ({len(real_seeds)} detector seeds {real_seeds}) ===', flush=True)
    perseed = pd.DataFrame(sweep(data, plan, base_detector, 'real', seeds=real_seeds))
    perseed.to_csv(OUT / 'results_perseed.csv', index=False)
    real_df = aggregate_seeds(perseed)
    real_df.to_csv(OUT / 'results.csv', index=False)

    if args.reps > 0:
        print(f'\n=== NULL baseline ({args.reps} rewirings) ===', flush=True)
        null_rows = []
        for rep in range(args.reps):
            print(f'-- rewiring {rep+1}/{args.reps} --', flush=True)
            rng = np.random.default_rng(args.seed + rep)
            t0 = time.time()
            inc_n, swapped, attempts = rewire_bipartite(data['incidence'], rng)
            print(f'  {swapped:,} swaps / {attempts:,} attempts ({time.time()-t0:.0f}s)', flush=True)
            data_n = dict(data)
            data_n['incidence'] = inc_n
            data_n['set_parts_df'] = build_null_set_parts(data['set_parts_df'], inc_n)
            for r in sweep(data_n, plan, base_detector, f'null{rep}', seeds=(args.seed,)):
                r['rep'] = rep
                null_rows.append(r)
            pd.DataFrame(null_rows).to_csv(OUT / 'null_results.csv', index=False)
        null_agg = aggregate(pd.DataFrame(null_rows))
        null_agg.to_csv(OUT / 'null_aggregated.csv', index=False)

        print('\n=== REAL vs NULL (degree ranker, ARI) ===', flush=True)
        base = real_df[(real_df.ranker == 'degree') & (real_df.pct_removed == 0)]['ARI_U'].iloc[0]
        print(f'  baseline ARI = {base:.4f}')
        for pct in [p for p, _ in plan]:
            r = real_df[(real_df.ranker == 'degree') & (real_df.pct_removed == pct)]
            na = null_agg[(null_agg.ranker == 'degree') & (null_agg.pct_removed == pct)]
            if r.empty or na.empty:
                continue
            rv, sd, nm = r['ARI_U'].iloc[0], r['ARI_U_std'].iloc[0], na['ARI_U_mean'].iloc[0]
            print(f'  pct={pct:>4.0f}%  real={rv:.4f}±{sd:.4f} ({rv-base:+.4f})  null={nm:.4f}  '
                  f'real-null={rv-nm:+.4f}  {"REAL>null" if rv>nm else "real<=null"}', flush=True)

    print(f'\nSaved to {OUT}/', flush=True)


if __name__ == '__main__':
    main()
