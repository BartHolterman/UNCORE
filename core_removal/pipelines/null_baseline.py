import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import load_lego_bipartite
from coreness.pipelines.local_centralization import (
    build_incidence as build_sparse_incidence,
    local_centralization,
)
from core_removal.pipelines.core_removal_nmi import (
    compute_theme_metrics, build_graph, lcc_frac, evaluate_cell,
    REMOVAL_PERCENTAGES, DETECTORS, output_dir,
)

METRICS = ['degree', 'theme_spread', 'theme_entropy', 'combined',
           'k_shell', 'peer_ratio', 'nestedness']

SWAPS_PER_EDGE = 5
DEFAULT_REPS = 5


def rewire_bipartite(incidence, rng):
    """Degree-preserving edge-swap rewiring (SWAPS_PER_EDGE swaps per edge); return (new incidence, n_swaps, n_attempts)."""
    edges = []
    for s, parts in incidence.items():
        for p in parts:
            edges.append((s, p))
    m = len(edges)
    target = SWAPS_PER_EDGE * m
    edge_set = set(edges)

    swapped = 0
    attempts = 0
    cap = target * 5
    while swapped < target and attempts < cap:
        i = int(rng.integers(0, m))
        j = int(rng.integers(0, m))
        attempts += 1
        if i == j:
            continue
        a, b = edges[i]
        c, d = edges[j]
        if a == c or b == d:
            continue
        if (a, d) in edge_set or (c, b) in edge_set:
            continue
        edge_set.discard((a, b))
        edge_set.discard((c, d))
        edge_set.add((a, d))
        edge_set.add((c, b))
        edges[i] = (a, d)
        edges[j] = (c, b)
        swapped += 1

    new_inc = {s: set() for s in incidence}
    for s, p in edge_set:
        new_inc[s].add(p)
    return new_inc, swapped, attempts


def build_set_parts_df(set_parts_df_orig, new_incidence):
    """Rebuild the set-part table for a rewired incidence, keeping each set's original metadata."""
    meta_cols = ['set_num', 'theme_id', 'top_theme_id', 'top_theme_name', 'name', 'year']
    set_meta = set_parts_df_orig.drop_duplicates('set_num')[meta_cols]
    rows = [(s, p) for s, parts in new_incidence.items() for p in parts]
    edges = pd.DataFrame(rows, columns=['set_num', 'part_num'])
    return edges.merge(set_meta, on='set_num', how='left')


def compute_rankers(set_parts_df, part_list, set_list, incidence, G_baseline):
    """Per-part ranking scores: theme metrics plus k-shell, peer ratio and nestedness."""
    df = compute_theme_metrics(set_parts_df)
    df = df.loc[df.index.intersection(part_list)]

    cn = nx.core_number(G_baseline)
    p2j = {p: j for j, p in enumerate(part_list)}
    df['k_shell'] = pd.Series({p: cn.get(('v', p2j[p]), 0) for p in df.index})

    B = build_sparse_incidence(part_list, set_list, incidence)
    lc = local_centralization(B)
    df['peer_ratio'] = pd.Series(lc['ratio_mean'].values, index=part_list).reindex(df.index).fillna(0.0)
    df['nestedness'] = pd.Series(lc['nestedness'].values, index=part_list).reindex(df.index).fillna(0.0)
    return df


def run_one_rewiring(rep, data, removal_plan, rng, detector):
    """Rewire once, re-rank parts on the rewired graph and run the removal sweep for every ranker; return result rows."""
    set_list         = data['set_list']
    part_list        = data['part_list']
    incidence        = data['incidence']
    set_parts_df     = data['set_parts_df']
    set_theme_labels = data['set_theme_labels']

    t0 = time.time()
    incidence_n, swapped, attempts = rewire_bipartite(incidence, rng)
    print(f'  rewiring: {swapped:,} swaps / {attempts:,} attempts in {time.time()-t0:.1f}s', flush=True)

    set_parts_n = build_set_parts_df(set_parts_df, incidence_n)

    t0 = time.time()
    G_base = build_graph(set_list, part_list, incidence_n)
    print(f'  baseline graph: {time.time()-t0:.1f}s', flush=True)

    t0 = time.time()
    metric_df = compute_rankers(set_parts_n, part_list, set_list, incidence_n, G_base)
    print(f'  rankers: {time.time()-t0:.1f}s', flush=True)

    rows = []
    lcc_b = lcc_frac(G_base)
    _, nmi_b, ari_b, n_comm_b = evaluate_cell(G_base, set_list, set_theme_labels, detector)
    print(f'  baseline NMI={nmi_b:.4f} ARI={ari_b:.4f} LCC={lcc_b:.3f}', flush=True)

    for m in METRICS:
        rows.append({'rep': rep, 'ranker': m, 'pct_removed': 0.0, 'n_removed': 0,
                     'NMI_U': nmi_b, 'ARI_U': ari_b, 'lcc_frac': lcc_b, 'n_communities': n_comm_b})

    ranked = {m: metric_df[m].sort_values(ascending=False).index.tolist() for m in METRICS}
    for m in METRICS:
        for pct, n_remove in removal_plan:
            if n_remove == 0:
                continue
            removed = set(ranked[m][:n_remove])
            keep = [p for p in part_list if p not in removed]
            t1 = time.time()
            G = build_graph(set_list, keep, incidence_n)
            lcc = lcc_frac(G)
            _, nmi, ari, n_comm = evaluate_cell(G, set_list, set_theme_labels, detector)
            rows.append({'rep': rep, 'ranker': m, 'pct_removed': float(pct),
                         'n_removed': n_remove, 'NMI_U': nmi, 'ARI_U': ari,
                         'lcc_frac': lcc, 'n_communities': n_comm})
            print(f'  [{m:>14s}] pct={pct:>4.1f}% NMI={nmi:.4f} ARI={ari:.4f} LCC={lcc:.3f}  ({time.time()-t1:.1f}s)', flush=True)
    return rows


def aggregate(df):
    """Mean, sd and 5th/95th percentiles of each score over rewirings, per ranker and removal %."""
    grouped = df.groupby(['ranker', 'pct_removed'])
    out = []
    for (rk, pct), sub in grouped:
        row = {'ranker': rk, 'pct_removed': pct, 'n_reps': len(sub)}
        for col in ['NMI_U', 'ARI_U', 'lcc_frac', 'n_communities']:
            v = sub[col].dropna().values
            if len(v) == 0:
                continue
            row[f'{col}_mean'] = float(np.mean(v))
            row[f'{col}_std']  = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            row[f'{col}_p5']   = float(np.quantile(v, 0.05))
            row[f'{col}_p95']  = float(np.quantile(v, 0.95))
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=DEFAULT_REPS,
                    help='Number of independent rewirings (default 5)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--aggregate-only', action='store_true',
                    help='Skip the sweep, just re-aggregate the existing null_results.csv')
    ap.add_argument('--method', choices=sorted(DETECTORS), default='plain',
                    help="community detector matching core_removal_nmi: 'plain' "
                         "bipartite-unaware Louvain (legacy), 'barber' LP-BRIM, or "
                         "'barber_lv' Louvain-seeded BRIM. Non-plain methods read/write "
                         "a method-tagged output dir (own null_results.csv).")
    ap.add_argument('--exclude-nonbuilding', action='store_true',
                    help="drop non-building content (spares, merchandise, "
                         "separate-ecosystem themes/categories) before building "
                         "the graph; reads/writes a 'filtered_lwcc' output dir. "
                         "Must match the core_removal_nmi run being compared against.")
    args = ap.parse_args()

    detector = DETECTORS[args.method]
    OUTPUT_DIR = output_dir(args.method, args.exclude_nonbuilding)
    print(f"null baseline: detector = {args.method}  "
          f"exclude_nonbuilding={args.exclude_nonbuilding}  ->  {OUTPUT_DIR}/", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / 'null_results.csv'

    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        done_reps = set(existing_df['rep'].astype(int).unique())
        all_rows = existing_df.to_dict('records')
        print(f'Resuming: {len(done_reps)} reps already done: {sorted(done_reps)}', flush=True)
    else:
        done_reps = set()
        all_rows = []

    if not args.aggregate_only:
        data = load_lego_bipartite(exclude_nonbuilding=args.exclude_nonbuilding)
        n_parts = len(data['part_list'])
        removal_plan = []
        seen = set()
        for pct in REMOVAL_PERCENTAGES:
            n_remove = int(round(pct/100.0 * n_parts))
            if n_remove >= n_parts or n_remove in seen:
                continue
            seen.add(n_remove)
            removal_plan.append((pct, n_remove))

        for rep in range(args.reps):
            if rep in done_reps:
                continue
            print(f'\n=== Rewiring {rep+1}/{args.reps} (rep id {rep}) ===', flush=True)
            rng = np.random.default_rng(args.seed + rep)
            rows = run_one_rewiring(rep, data, removal_plan, rng, detector)
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    agg = aggregate(df)
    agg.to_csv(OUTPUT_DIR / 'null_aggregated.csv', index=False)
    n_reps_total = df['rep'].nunique() if not df.empty else 0
    print(f'\nSaved:\n  {csv_path} ({len(df)} rows, {n_reps_total} reps)')
    print(f'  {OUTPUT_DIR / "null_aggregated.csv"} ({len(agg)} cells)')


if __name__ == '__main__':
    main()
