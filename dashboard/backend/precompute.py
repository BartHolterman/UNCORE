import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUTPUT_DIR   = SCRIPT_DIR.parent / 'output'

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import load_lego_bipartite
from core_removal.pipelines.core_removal_nmi import (
    compute_theme_metrics, build_graph, part_betweenness,
)
from coreness.pipelines.local_centralization import (
    build_incidence as build_sparse_incidence,
    local_centralization,
)
import networkx as nx


def build_parts_table(data, with_betweenness=False):
    """One row per part with every ranker score (degree, label metrics, k-shell, peer ratio, nestedness, optionally exact betweenness)."""
    part_list    = data['part_list']
    set_list     = data['set_list']
    incidence    = data['incidence']
    set_parts_df = data['set_parts_df']
    parts_df     = data['parts_df']

    print('  building graph...')
    G = build_graph(set_list, part_list, incidence)

    print('  theme-based metrics...')
    theme = compute_theme_metrics(set_parts_df)
    theme = theme.loc[theme.index.intersection(part_list)]

    print('  k_shell...')
    cn = nx.core_number(G)
    p2j = {p: j for j, p in enumerate(part_list)}
    k_shell = pd.Series({p: cn.get(('v', p2j[p]), 0) for p in part_list},
                        name='k_shell')

    print('  peer_ratio + nestedness...')
    B = build_sparse_incidence(part_list, set_list, incidence)
    lc = local_centralization(B)
    peer_ratio = pd.Series(lc['ratio_mean'].values, index=part_list,
                           name='peer_ratio').fillna(0.0)
    nestedness = pd.Series(lc['nestedness'].values, index=part_list,
                           name='nestedness').fillna(0.0)

    df = pd.DataFrame(index=pd.Index(part_list, name='part_num'))
    df = df.join(theme, how='left')
    df['k_shell']    = k_shell
    df['peer_ratio'] = peer_ratio
    df['nestedness'] = nestedness

    if with_betweenness:
        print('  betweenness (exact, slow ~30-60min)...')
        betw = part_betweenness(G, part_list)
        df['betweenness'] = betw.reindex(df.index).fillna(0.0)

    df = df.merge(parts_df[['part_num', 'name', 'part_cat_id']],
                  left_index=True, right_on='part_num', how='left')

    cols = ['part_num', 'name', 'part_cat_id',
            'degree', 'theme_spread', 'theme_entropy', 'combined',
            'k_shell', 'peer_ratio', 'nestedness']
    if with_betweenness:
        cols.append('betweenness')
    df = df[cols].fillna({'name': '', 'part_cat_id': -1}).fillna(0.0)
    df['part_cat_id'] = df['part_cat_id'].astype(int)
    df['degree']      = df['degree'].astype(int)
    df['theme_spread'] = df['theme_spread'].astype(int)
    df['k_shell']     = df['k_shell'].astype(int)
    return df


VARIANTS = [
    ('parts_rankers.csv',          {'exclude_nonbuilding': False}),
    ('parts_rankers_filtered.csv', {'exclude_nonbuilding': True}),
]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--with-betweenness', action='store_true',
                    help='also compute exact betweenness (slow, ~30-60 min/graph)')
    ap.add_argument('--variant', choices=['full', 'filtered', 'all'], default='all',
                    help='which parts table(s) to (re)build')
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data_dir = PROJECT_ROOT / 'data'

    variants = VARIANTS
    if args.variant == 'full':
        variants = [v for v in VARIANTS if not v[1]['exclude_nonbuilding']]
    elif args.variant == 'filtered':
        variants = [v for v in VARIANTS if v[1]['exclude_nonbuilding']]

    for fname, kwargs in variants:
        print(f'\n=== {fname}  ({kwargs}) ===')
        data = load_lego_bipartite(data_dir=data_dir, **kwargs)
        df = build_parts_table(data, with_betweenness=args.with_betweenness)
        out_path = OUTPUT_DIR / fname
        df.to_csv(out_path, index=False)
        print(f'Wrote {out_path} ({len(df)} rows)')
        print(df.head(5).to_string(index=False))


if __name__ == '__main__':
    main()
