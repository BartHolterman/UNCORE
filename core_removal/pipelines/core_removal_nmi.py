import sys
import os
import time
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import entropy as sci_entropy
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

SCRIPT_DIR    = Path(__file__).resolve().parent
PROJECT_ROOT  = SCRIPT_DIR.parent.parent
OUTPUT_SUFFIX = 'full_lwcc'

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import load_lego_bipartite
from community_detection.methods import bipartite_louvain, barber_brim, louvain_brim
from coreness.pipelines.local_centralization import (
    build_incidence as build_sparse_incidence,
    local_centralization,
)

DETECTORS = {'plain': bipartite_louvain, 'barber': barber_brim,
             'barber_lv': louvain_brim}


def output_dir(method, exclude_nonbuilding=False):
    tag = 'filtered_lwcc' if exclude_nonbuilding else OUTPUT_SUFFIX
    base = SCRIPT_DIR.parent / 'output' / f'lego_core_removal_{tag}'
    return base if method == 'plain' else base.with_name(f'{base.name}_{method}')


REMOVAL_PERCENTAGES = [0, 1, 2, 5, 10, 20, 30, 50, 70, 90, 95]

METRICS = ['degree', 'theme_spread', 'theme_entropy', 'combined',
           'k_shell', 'peer_ratio', 'nestedness', 'betweenness']

COLORS = {
    'degree':        'steelblue',
    'theme_spread':  'coral',
    'theme_entropy': 'mediumseagreen',
    'combined':      'goldenrod',
    'k_shell':       'darkviolet',
    'peer_ratio':    'crimson',
    'nestedness':    'teal',
    'betweenness':   'navy',
}


def compute_theme_metrics(set_parts_df):
    """Per-part degree, number of distinct themes, theme entropy, and 'combined' (mean of the
    three min-max normalised)."""
    deg = set_parts_df.groupby('part_num')['set_num'].nunique().rename('degree')
    spread = (set_parts_df.groupby('part_num')['top_theme_id']
              .nunique().rename('theme_spread'))
    theme_counts = (set_parts_df.groupby(['part_num', 'top_theme_id'])
                    .size().reset_index(name='n'))

    def _H(group):
        probs = group['n'].values / group['n'].sum()
        return sci_entropy(probs)
    ent = (theme_counts.groupby('part_num').apply(_H, include_groups=False)
           .rename('theme_entropy'))

    df = pd.concat([deg, spread, ent], axis=1).fillna(0)

    def _norm(s):
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn) if mx > mn else s * 0.0
    df['combined'] = (_norm(df['degree'])
                      + _norm(df['theme_spread'])
                      + _norm(df['theme_entropy'])) / 3.0
    return df


def part_betweenness(G_baseline, part_list):
    """Betweenness per part; approximated from BETW_PIVOTS random sources if that env var is set."""
    import igraph as ig
    nodes = list(G_baseline.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    edges = [(idx[a], idx[b]) for a, b in G_baseline.edges()]
    g = ig.Graph(n=len(nodes), edges=edges, directed=False)
    pivots = int(os.environ.get('BETW_PIVOTS', '0'))
    if 0 < pivots < g.vcount():
        import random
        srcs = random.Random(0).sample(range(g.vcount()), pivots)
        bc = g.betweenness(sources=srcs)
    else:
        bc = g.betweenness()
    p2j = {p: j for j, p in enumerate(part_list)}
    return pd.Series({p: bc[idx[('v', p2j[p])]] for p in part_list})


def compute_part_rankers(set_parts_df, part_list, set_list, incidence, G_baseline):
    """DataFrame indexed by part with one score column per ranker in METRICS."""
    df = compute_theme_metrics(set_parts_df)
    df = df.loc[df.index.intersection(part_list)]

    cn = nx.core_number(G_baseline)
    p2j = {p: j for j, p in enumerate(part_list)}
    df['k_shell'] = pd.Series(
        {p: cn.get(('v', p2j[p]), 0) for p in df.index}
    )

    B = build_sparse_incidence(part_list, set_list, incidence)
    lc = local_centralization(B)
    peer = pd.Series(lc['ratio_mean'].values, index=part_list).fillna(0.0)
    nest = pd.Series(lc['nestedness'].values, index=part_list).fillna(0.0)
    df['peer_ratio'] = peer.reindex(df.index).fillna(0.0)
    df['nestedness'] = nest.reindex(df.index).fillna(0.0)

    betw = part_betweenness(G_baseline, part_list)
    df['betweenness'] = betw.reindex(df.index).fillna(0.0)

    return df


def build_graph(set_list, remaining_parts, incidence):
    """Bipartite graph with set nodes ('u', i) and part nodes ('v', j), using only remaining_parts."""
    s2i = {s: i for i, s in enumerate(set_list)}
    p2i = {p: i for i, p in enumerate(remaining_parts)}
    G = nx.Graph()
    G.add_nodes_from([('u', i) for i in range(len(set_list))], bipartite=0)
    G.add_nodes_from([('v', j) for j in range(len(remaining_parts))], bipartite=1)
    for s, parts in incidence.items():
        if s not in s2i:
            continue
        for p in parts:
            if p in p2i:
                G.add_edge(('u', s2i[s]), ('v', p2i[p]))
    return G


def lcc_frac(G):
    n = G.number_of_nodes()
    if n == 0:
        return 0.0
    largest = max((len(c) for c in nx.connected_components(G)), default=0)
    return largest / n


def evaluate_cell(G, set_list, set_theme_labels, detector=bipartite_louvain):
    """Run detector and score set-side communities vs labels (label -1 ignored).
    Returns (mapping, nmi, ari, n_communities)."""
    mapping = detector(G)
    pred_u = np.array([mapping.get(('u', i), -1) for i in range(len(set_list))])
    mask = set_theme_labels >= 0
    if mask.sum() > 0:
        nmi = normalized_mutual_info_score(set_theme_labels[mask], pred_u[mask])
        ari = adjusted_rand_score(set_theme_labels[mask], pred_u[mask])
    else:
        nmi = ari = np.nan
    n_communities = len(set(mapping.values()))
    return mapping, nmi, ari, n_communities


def summarize_communities(mapping, set_list, part_list, set_theme_labels, themes_df):
    """One row per community: set/part counts, dominant theme, purity and theme breakdown."""
    comm_sets, comm_parts = {}, {}
    for node, cid in mapping.items():
        kind, idx = node
        if kind == 'u':
            comm_sets.setdefault(cid, []).append(idx)
        else:
            comm_parts.setdefault(cid, []).append(idx)

    theme_name = dict(zip(themes_df['top_theme_id'], themes_df['top_theme_name']))

    rows = []
    for cid in set(comm_sets) | set(comm_parts):
        s_idx = comm_sets.get(cid, [])
        p_idx = comm_parts.get(cid, [])
        all_themes = [int(set_theme_labels[i]) for i in s_idx]
        labelled = [t for t in all_themes if t >= 0]
        n_unlabelled = len(all_themes) - len(labelled)

        if labelled:
            counter = Counter(labelled)
            top_theme, top_count = counter.most_common(1)[0]
            purity = top_count / len(labelled)
            dom_name = theme_name.get(top_theme, str(top_theme))
            ordered = counter.most_common()
        else:
            top_theme, purity, dom_name = -1, 0.0, 'unknown'
            ordered = []

        parts_b = [f'{tid}:{theme_name.get(tid, str(tid))}:{cnt}'
                   for tid, cnt in ordered]
        if n_unlabelled > 0:
            parts_b.append(f'-1:unknown:{n_unlabelled}')
        breakdown = '|'.join(parts_b)

        top_sets = '|'.join(set_list[i] for i in s_idx[:5])
        rows.append({
            'community_id': cid,
            'n_sets': len(s_idx),
            'n_parts': len(p_idx),
            'dominant_theme_id': int(top_theme),
            'dominant_theme_name': dom_name,
            'theme_purity': round(purity, 4),
            'top_set_nums': top_sets,
            'theme_breakdown': breakdown,
        })
    return (pd.DataFrame(rows)
            .sort_values('n_sets', ascending=False)
            .reset_index(drop=True))


def _seeded(base_detector, s):
    return lambda G: base_detector(G, seed=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=sorted(DETECTORS), default='plain',
                    help="community detector: 'plain' bipartite-unaware Louvain "
                         "(legacy), 'barber' LP-BRIM, or 'barber_lv' Louvain-seeded "
                         "BRIM. Non-plain methods write to a method-tagged dir.")
    ap.add_argument('--exclude-nonbuilding', action='store_true',
                    help="drop non-building content (spares, merchandise, "
                         "separate-ecosystem themes/categories) before building "
                         "the graph; writes to a 'filtered_lwcc' output dir.")
    ap.add_argument('--detector-seeds', type=int, default=5,
                    help='detector seeds to average the real sweep over (error band)')
    ap.add_argument('--seed', type=int, default=42,
                    help='first detector seed (seeds are seed..seed+detector_seeds-1)')
    args = ap.parse_args()
    base_detector = DETECTORS[args.method]
    seeds = list(range(args.seed, args.seed + args.detector_seeds))
    OUTPUT_DIR = output_dir(args.method, args.exclude_nonbuilding)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"detector = {args.method}  exclude_nonbuilding={args.exclude_nonbuilding}"
          f"  ->  {OUTPUT_DIR}/")

    data_dir = PROJECT_ROOT / 'data'

    print("LEGO: bipartite Louvain vs core-part removal (6 rankers)")
    data = load_lego_bipartite(data_dir=data_dir,
                               exclude_nonbuilding=args.exclude_nonbuilding)

    set_list         = data['set_list']
    part_list        = data['part_list']
    incidence       = data['incidence']
    set_theme_labels = data['set_theme_labels']
    set_parts_df     = data['set_parts_df']
    themes_df        = data['themes_df']

    print("Building baseline bipartite graph...")
    t0 = time.time()
    G_baseline = build_graph(set_list, part_list, incidence)
    print(f"  built in {time.time() - t0:.1f}s")

    print("Computing per-part ranker columns...")
    t0 = time.time()
    metric_df = compute_part_rankers(set_parts_df, part_list, set_list,
                                     incidence, G_baseline)
    print(f"  done in {time.time() - t0:.1f}s")
    print(metric_df.describe().round(3))

    n_parts = len(metric_df)
    removal_plan = []
    seen_counts = set()
    for pct in REMOVAL_PERCENTAGES:
        n_remove = int(round(pct / 100.0 * n_parts))
        if n_remove >= n_parts or n_remove in seen_counts:
            continue
        seen_counts.add(n_remove)
        removal_plan.append((pct, n_remove))

    results, comm_summaries = [], []
    print(f"\nDetector seeds (real-sweep error band): {seeds}")

    def eval_seeds(G):
        lcc = lcc_frac(G)
        per, map0 = [], None
        for i, s in enumerate(seeds):
            mp, nmi, ari, nc = evaluate_cell(G, set_list, set_theme_labels,
                                             _seeded(base_detector, s))
            per.append((nmi, ari, nc))
            if i == 0:
                map0 = mp
        return per, map0, lcc

    def agg_row(metric, pct, n_removed, n_remaining, per, lcc):
        nmis = [p[0] for p in per]; aris = [p[1] for p in per]; ncs = [p[2] for p in per]
        std = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        return {
            'metric': metric, 'pct_removed': float(pct), 'n_removed': n_removed,
            'n_parts_remaining': n_remaining, 'n_seeds': len(per),
            'NMI_U': float(np.mean(nmis)), 'NMI_U_std': std(nmis),
            'NMI_U_min': float(np.min(nmis)), 'NMI_U_max': float(np.max(nmis)),
            'ARI_U': float(np.mean(aris)), 'ARI_U_std': std(aris),
            'ARI_U_min': float(np.min(aris)), 'ARI_U_max': float(np.max(aris)),
            'lcc_frac': lcc, 'n_communities': float(np.mean(ncs)),
        }

    print("\nBaseline cell (pct=0)...")
    t0 = time.time()
    per_base, map0_base, lcc_base = eval_seeds(G_baseline)
    print(f"  NMI={np.mean([p[0] for p in per_base]):.4f}  "
          f"ARI={np.mean([p[1] for p in per_base]):.4f}  LCC={lcc_base:.3f}  "
          f"({time.time() - t0:.1f}s, {len(seeds)} seeds)")
    cs_base = summarize_communities(map0_base, set_list, part_list,
                                    set_theme_labels, themes_df)

    for metric in METRICS:
        results.append(agg_row(metric, 0.0, 0, len(part_list), per_base, lcc_base))
        df_cs = cs_base.copy()
        df_cs.insert(0, 'pct_removed', 0.0)
        df_cs.insert(0, 'metric', metric)
        comm_summaries.append(df_cs)

    ranked = {m: metric_df[m].sort_values(ascending=False).index.tolist()
              for m in METRICS}

    for metric in METRICS:
        for pct, n_remove in removal_plan:
            if n_remove == 0:
                continue
            removed = set(ranked[metric][:n_remove])
            keep = [p for p in part_list if p not in removed]

            t0 = time.time()
            G = build_graph(set_list, keep, incidence)
            per, map0, lcc = eval_seeds(G)
            results.append(agg_row(metric, pct, n_remove, len(keep), per, lcc))

            df_cs = summarize_communities(map0, set_list, part_list,
                                          set_theme_labels, themes_df)
            df_cs.insert(0, 'pct_removed', float(pct))
            df_cs.insert(0, 'metric', metric)
            comm_summaries.append(df_cs)

            print(f"  [{metric:>14s}] pct={pct:>4.1f}%  remove={n_remove:>5d}  "
                  f"NMI={np.mean([p[0] for p in per]):.4f}  "
                  f"ARI={np.mean([p[1] for p in per]):.4f}  LCC={lcc:.3f}  "
                  f"({time.time() - t0:.1f}s)")

    df = (pd.DataFrame(results)
          .sort_values(['metric', 'n_removed'])
          .reset_index(drop=True))
    df.to_csv(OUTPUT_DIR / 'results.csv', index=False)

    pd.concat(comm_summaries, ignore_index=True).to_csv(
        OUTPUT_DIR / 'community_summary.csv', index=False
    )

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    panels = [
        (axes[0], 'NMI_U',    'NMI'),
        (axes[1], 'ARI_U',    'ARI'),
        (axes[2], 'lcc_frac', 'LCC fraction'),
    ]
    for ax, col, label in panels:
        for metric in METRICS:
            sub = df[df['metric'] == metric].sort_values('pct_removed')
            y = sub[col] * 100 if col == 'lcc_frac' else sub[col]
            if f'{col}_min' in sub.columns:
                ax.fill_between(sub['pct_removed'], sub[f'{col}_min'],
                                sub[f'{col}_max'], color=COLORS[metric],
                                alpha=0.12, linewidth=0)
            ax.plot(sub['pct_removed'], y, marker='o',
                    label=metric, color=COLORS[metric],
                    linewidth=2, markersize=5)
        ax.set_xlabel('% most-core parts removed')
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    axes[2].set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'nmi_vs_core_removal.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nSaved to {OUTPUT_DIR}/")
    print(f"  results.csv ({len(df)} rows)")
    print(f"  community_summary.csv")
    print(f"  nmi_vs_core_removal.png")


if __name__ == '__main__':
    main()
