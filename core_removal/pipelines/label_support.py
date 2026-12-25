import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sps

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.characterize_core import load
from core_removal.pipelines.core_removal_nmi import compute_theme_metrics

OUT = ROOT / 'core_removal/output/label_support'
CUT = ROOT / 'core_removal/output/cutoff'
HELD = ROOT / 'core_removal/output/heldout/heldout_summary.csv'
FIXED_PCT = 5.0
MAIN = ['lego', 'newsgroups', 'mtg', 'recipes', 'coauthorship', 'protein', 'corporate']
HELDOUT = ['movielens', 'pollinators', 'sider', 'airports', 'debian']
SIBLINGS = {'lego': ['leaf_theme', 'decade'], 'newsgroups': ['top_group'],
            'corporate': ['sector'], 'airports': ['continent'], 'mtg': ['color']}
Z_SUPPORTED = 3.0


def picks():
    """Map each dataset to its cut-off removal % (absQ_max criterion, degree ranker), incl. held-out networks."""
    out = {}
    d = pd.read_csv(CUT / 'criteria_real.csv')
    d = d[(d.ranker == 'degree') & (d.criterion == 'absQ_max')]
    out.update({r.dataset: float(r.pick) for r in d.itertuples()})
    h = pd.read_csv(HELD)
    out.update({r.network: float(r.pick_pct) for r in h.itertuples()})
    return out


def _encode_names(set_list, names):
    """Encode per-set label values as integer ids (-1 if missing); return (ids, sorted distinct values)."""
    present = sorted({v for v in names.values() if v is not None})
    to_id = {v: i for i, v in enumerate(present)}
    return np.array([to_id[names[s]] if names.get(s) is not None else -1 for s in set_list]), present


def load_with_label(dataset, label):
    """Load a dataset with its primary label or a sibling labelling from SIBLINGS; return (data, labels, names)."""
    data, _ = load(dataset, exclude_nonbuilding=(dataset == 'lego'))
    set_list = data['set_list']
    if label == 'primary':
        lab = np.asarray(data['set_theme_labels'])
        names = list(data['themes_df']['top_theme_name']) if 'themes_df' in data else None
        return data, lab, names
    if dataset == 'lego' and label == 'leaf_theme':
        sd = data['sets_df']
        m = {s: (int(t) if pd.notna(t) else None) for s, t in zip(sd['set_num'], sd['theme_id'])}
        lab, present = _encode_names(set_list, {s: m.get(s) for s in set_list})
        return data, lab, present
    if dataset == 'lego' and label == 'decade':
        sd = data['sets_df']
        m = {s: (int(y) // 10 * 10 if pd.notna(y) else None) for s, y in zip(sd['set_num'], sd['year'])}
        lab, present = _encode_names(set_list, {s: m.get(s) for s in set_list})
        return data, lab, present
    if dataset == 'newsgroups' and label == 'top_group':
        sd = data['sets_df']
        m = dict(zip(sd['set_num'], sd['top_theme_name']))
        lab, present = _encode_names(set_list, {s: str(m[s]).split('.')[0] for s in set_list})
        return data, lab, present
    if dataset == 'corporate' and label == 'sector':
        from utils.load_corporate import load_corporate_nodes
        nodes = load_corporate_nodes(country=None, label_col='Sector2', listed_only=True)
        m = dict(zip(nodes['firmId'], nodes['Sector2']))
        lab, present = _encode_names(set_list, {s: m.get(s) for s in set_list})
        return data, lab, present
    if dataset == 'airports' and label == 'continent':
        from utils.load_heldout import load_airports_bipartite
        d2 = load_airports_bipartite(label='continent', verbose=False)
        assert list(d2['set_list']) == list(set_list) and list(d2['part_list']) == list(data['part_list'])
        return data, np.asarray(d2['set_theme_labels']), list(d2['themes_df']['top_theme_name'])
    if dataset == 'mtg' and label == 'color':
        from utils.load_mtg import load_mtg_bipartite
        d2 = load_mtg_bipartite(label='color', verbose=False)
        assert list(d2['set_list']) == list(set_list) and list(d2['part_list']) == list(data['part_list'])
        return data, np.asarray(d2['set_theme_labels']), list(d2['themes_df']['top_theme_name'])
    raise SystemExit(f'no label {label!r} for {dataset}; siblings: {SIBLINGS}')


def degree_order(data, part_list):
    df = compute_theme_metrics(data['set_parts_df'])
    df = df.loc[df.index.intersection(part_list)]
    return df['degree'].sort_values(ascending=False).index.tolist()


def to_sets(inc, set_list, part_list, keep):
    """Return, per set, the part_list column indices of its kept parts."""
    p2j = {p: j for j, p in enumerate(part_list)}
    keepj = {p2j[p] for p in keep}
    return [{p2j[p] for p in inc[s] if p2j[p] in keepj} for s in set_list]


def to_csr(sets, n_items):
    rows = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    cols = np.fromiter((j for s in sets for j in s), dtype=np.int64, count=int(rows.size))
    return sps.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(len(sets), n_items))


def support(A, labels):
    """Mean shared items per same-label vs different-label object pair, and their ratio.
    'raw' counts shared items; 'adj' weights each item by 1/degree.
    """
    k = np.asarray(A.sum(1)).ravel()
    d = np.asarray(A.sum(0)).ravel()
    w = np.zeros(d.shape, dtype=float)
    nz = d > 0
    w[nz] = 1.0 / d[nz]
    labelled = labels >= 0
    alive = labelled & (k > 0)
    idx = np.where(alive)[0]
    uniq, linv = np.unique(labels[idx], return_inverse=True)
    Y = sps.csr_matrix((np.ones(idx.size), (linv, idx)), shape=(uniq.size, A.shape[0]))
    N = (Y @ A).tocsr()
    Al = A[idx]
    n_c = np.asarray(Al.sum(0)).ravel()
    N2 = N.multiply(N)
    diag_raw = float(k[idx].sum())
    diag_adj = float((Al @ w).sum())
    within_raw = float(N2.sum()) - diag_raw
    within_adj = float((N2 @ w).sum()) - diag_adj
    total_raw = float((n_c ** 2).sum()) - diag_raw
    total_adj = float((n_c ** 2 * w).sum()) - diag_adj
    sizes = np.bincount(linv)
    n = idx.size
    wp = float((sizes * (sizes - 1)).sum())
    tp = float(n * (n - 1))
    bp = tp - wp
    out = {'n_labelled': int(labelled.sum()), 'n_alive': int(n),
           'n_dropped': int((labelled & (k == 0)).sum()), 'n_labels_alive': int(uniq.size)}
    for nm, wi, tot in (('raw', within_raw, total_raw), ('adj', within_adj, total_adj)):
        W = wi / wp if wp > 0 else np.nan
        B = (tot - wi) / bp if bp > 0 else np.nan
        out[f'{nm}_within'] = W
        out[f'{nm}_between'] = B
        out[f'{nm}_ratio'] = W / B if (B and B > 0) else np.nan
    return out


def curveball(sets, rng, trades_per_object=10):
    """Curveball null: randomize memberships while preserving every object size and item degree."""
    S = [set(s) for s in sets]
    idx = [i for i, s in enumerate(S) if s]
    n = len(idx)
    for _ in range(trades_per_object * n):
        a = idx[rng.randrange(n)]
        b = idx[rng.randrange(n)]
        if a == b:
            continue
        sa, sb = S[a], S[b]
        shared = sa & sb
        a_only = list(sa - shared)
        b_only = list(sb - shared)
        if not a_only or not b_only:
            continue
        pool = a_only + b_only
        rng.shuffle(pool)
        na = len(a_only)
        S[a] = shared | set(pool[:na])
        S[b] = shared | set(pool[na:])
    return S


def null_stats(sets, n_items, labels, n_null, seed, trades, sampler='curveball'):
    """Mean and sd of the raw/adj support ratios over n_null degree-preserving randomizations."""
    vals = {'raw_ratio': [], 'adj_ratio': []}
    for i in range(n_null):
        if sampler == 'curveball':
            S = curveball(sets, random.Random(seed + i), trades)
        else:
            from core_removal.pipelines.null_baseline import rewire_bipartite
            inc = {a: set(s) for a, s in enumerate(sets) if s}
            new_inc, _, _ = rewire_bipartite(inc, np.random.default_rng(seed + i))
            S = [set(new_inc.get(a, ())) for a in range(len(sets))]
        st = support(to_csr(S, n_items), labels)
        for key in vals:
            vals[key].append(st[key])
    out = {}
    for key, v in vals.items():
        v = np.asarray(v, dtype=float)
        out[f'{key}_null_mean'] = float(np.nanmean(v))
        out[f'{key}_null_sd'] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else np.nan
    return out


def run(dataset, label, n_null, seed, trades, check_null=False, extra_pcts=()):
    """Label support (with null z-scores) at 0 %, 5 % and cut-off degree-ranked removal; writes <tag>.csv."""
    t_load = time.time()
    data, labels, names = load_with_label(dataset, label)
    inc, set_list, part_list = data['incidence'], data['set_list'], data['part_list']
    order = degree_order(data, part_list)
    n_items = len(part_list)
    pick = picks().get(dataset)
    if pick is None:
        raise SystemExit(f'no cut-off pick recorded for {dataset}')
    levels = [('baseline', 0.0), ('fixed_5', FIXED_PCT), ('cutoff', pick)]
    levels += [(f'extra_{p:g}', float(p)) for p in extra_pcts]
    print(f'[{dataset}/{label}] {len(set_list):,} objects x {n_items:,} items, '
          f'{sum(len(v) for v in inc.values()):,} edges, '
          f'{int((labels >= 0).sum()):,} labelled, {len(set(labels[labels >= 0]))} labels, '
          f'cut-off pick {pick:g} % (load {time.time() - t_load:.0f}s)', flush=True)
    tag = dataset if label == 'primary' else f'{dataset}_{label}'
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cache = [], {}
    for level, pct in levels:
        t0 = time.time()
        if pct in cache:
            row = dict(cache[pct]); row['level'] = level
            rows.append(row)
            continue
        n_remove = int(round(pct / 100.0 * n_items))
        removed = set(order[:n_remove])
        keep = [p for p in part_list if p not in removed]
        sets = to_sets(inc, set_list, part_list, keep)
        A = to_csr(sets, n_items)
        n_edges = int(A.nnz)
        obs = support(A, labels)
        nul = null_stats(sets, n_items, labels, n_null, seed, trades)
        row = {'dataset': dataset, 'label': label, 'level': level, 'pct_removed': pct,
               'n_removed': n_remove, 'n_items_left': len(keep), 'n_edges_left': n_edges,
               **obs, **nul, 'n_null': n_null, 'trades_per_object': trades}
        for nm in ('raw', 'adj'):
            sd = row[f'{nm}_ratio_null_sd']
            row[f'{nm}_z'] = (row[f'{nm}_ratio'] - row[f'{nm}_ratio_null_mean']) / sd if sd and sd > 0 else np.nan
            row[f'{nm}_excess'] = row[f'{nm}_ratio'] / row[f'{nm}_ratio_null_mean']
        row['frac_dropped'] = row['n_dropped'] / row['n_labelled'] if row['n_labelled'] else np.nan
        row['supported_adj'] = bool(row['adj_z'] >= Z_SUPPORTED)
        if check_null:
            alt = null_stats(sets, n_items, labels, n_null, seed + 500, trades, sampler='edge_swap')
            row.update({f'{k}_edgeswap': v for k, v in alt.items()})
        row['cell_seconds'] = round(time.time() - t0, 1)
        cache[pct] = row
        rows.append(row)
        print(f'  [{tag} {level:>8s} {pct:>4g}%] raw {row["raw_ratio"]:.3f} (null {row["raw_ratio_null_mean"]:.3f}'
              f' ± {row["raw_ratio_null_sd"]:.3f}, z {row["raw_z"]:+.1f}) | adj {row["adj_ratio"]:.3f} '
              f'(null {row["adj_ratio_null_mean"]:.3f} ± {row["adj_ratio_null_sd"]:.3f}, z {row["adj_z"]:+.1f})'
              f' | dropped {row["frac_dropped"]:.1%} | {row["cell_seconds"]}s'
              + (f' | edge-swap null raw {row["raw_ratio_null_mean_edgeswap"]:.3f} adj {row["adj_ratio_null_mean_edgeswap"]:.3f}'
                 if check_null else ''), flush=True)
        pd.DataFrame(rows).to_csv(OUT / f'{tag}.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT / f'{tag}.csv', index=False)
    print(f'[{tag}] DONE -> {OUT / (tag + ".csv")}', flush=True)


def summary():
    files = sorted(OUT.glob('*.csv'))
    files = [f for f in files if f.name != 'label_support_summary.csv']
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.level.isin(['baseline', 'fixed_5', 'cutoff'])]
    order = {d: i for i, d in enumerate(MAIN + HELDOUT)}
    df['_o'] = df.dataset.map(order)
    df['_l'] = (df.label != 'primary').astype(int)
    df = df.sort_values(['_l', '_o', 'label', 'pct_removed']).drop(columns=['_o', '_l'])
    df.to_csv(OUT / 'label_support_summary.csv', index=False)
    wide = []
    for (ds, lab), g in df.groupby(['dataset', 'label'], sort=False):
        g = g.set_index('level')
        r = {'network': ds, 'label': lab, 'pick %': g.loc['cutoff', 'pct_removed']}
        for lvl, nm in (('baseline', '0 %'), ('fixed_5', '5 %'), ('cutoff', 'pick')):
            r[f'raw {nm}'] = g.loc[lvl, 'raw_ratio']
            r[f'raw null {nm}'] = g.loc[lvl, 'raw_ratio_null_mean']
            r[f'adj {nm}'] = g.loc[lvl, 'adj_ratio']
            r[f'adj null {nm}'] = g.loc[lvl, 'adj_ratio_null_mean']
            r[f'adj z {nm}'] = g.loc[lvl, 'adj_z']
            r[f'dropped {nm}'] = g.loc[lvl, 'frac_dropped']
        wide.append(r)
    W = pd.DataFrame(wide)
    W.to_csv(OUT / 'label_support_table.csv', index=False)
    lines = ['| network | label | pick | raw 0 % (null) | raw 5 % (null) | raw pick (null) | '
             'adj 0 % (null, z) | adj 5 % (null, z) | adj pick (null, z) | dropped 5 % / pick |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for _, r in W.iterrows():
        lines.append(
            f"| {r['network']} | {r['label']} | {r['pick %']:g} % | "
            f"{r['raw 0 %']:.2f} ({r['raw null 0 %']:.2f}) | {r['raw 5 %']:.2f} ({r['raw null 5 %']:.2f}) | "
            f"{r['raw pick']:.2f} ({r['raw null pick']:.2f}) | "
            f"{r['adj 0 %']:.2f} ({r['adj null 0 %']:.2f}, {r['adj z 0 %']:+.0f}) | "
            f"{r['adj 5 %']:.2f} ({r['adj null 5 %']:.2f}, {r['adj z 5 %']:+.0f}) | "
            f"{r['adj pick']:.2f} ({r['adj null pick']:.2f}, {r['adj z pick']:+.0f}) | "
            f"{r['dropped 5 %']:.1%} / {r['dropped pick']:.1%} |")
    (OUT / 'label_support_table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset')
    ap.add_argument('--label', default='primary')
    ap.add_argument('--n-null', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--trades', type=int, default=20, help='curveball trades per object (20: converged on LEGO, see docs)')
    ap.add_argument('--extra-pcts', default='', help='additional removal %% levels, comma-separated')
    ap.add_argument('--check-null', action='store_true',
                    help='also sample the null with the thesis edge-swap rewiring (slow)')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.summary:
        summary()
        return
    if not a.dataset:
        ap.error('--dataset or --summary')
    extra = [float(x) for x in a.extra_pcts.split(',') if x.strip()]
    run(a.dataset, a.label, a.n_null, a.seed, a.trades, a.check_null, extra)


if __name__ == '__main__':
    main()
