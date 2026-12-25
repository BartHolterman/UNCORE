import sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.characterize_core import load
from core_removal.pipelines.rewiring_lib import (
    degrees, edge_concentration, degree_assortativity, core_parts_by_degree)

OUT = ROOT / 'plots' / 'output' / 'benefit_features'
LABEL_FREE_RANKERS = ['degree', 'k_shell', 'peer_ratio', 'nestedness', 'betweenness']
HELPS = {'lego', 'mtg', 'newsgroups'}

RESULTS = {
    'lego': (ROOT / 'core_removal/output/lego_core_removal_filtered_lwcc_barber_lv/results.csv', 'metric'),
    'mtg': (ROOT / 'mtg/output/mtg_core_removal_set_barber_lv/results.csv', 'ranker'),
    'newsgroups': (ROOT / 'newsgroups/output/ng_core_removal_barber_lv/results.csv', 'ranker'),
    'recipes': (ROOT / 'recipes/output/recipes_core_removal_barber_lv/results.csv', 'ranker'),
    'coauthorship': (ROOT / 'coauthorship/output/coauth_core_removal_barber_lv/results.csv', 'ranker'),
    'protein': (ROOT / 'protein/output/protein_core_removal_barber_lv/results.csv', 'ranker'),
}
CORP_CSV = ROOT / 'corporate/output/degree_vs_bridge/results_barber_lv.csv'
LABELFREE_PART = ROOT / 'plots/output/participation_labelfree/results.csv'
PCT_MAX = 20.0


def _extreme(series):
    """Value with the largest magnitude among removal levels up to PCT_MAX %."""
    s = series[series.index <= PCT_MAX + 0.5]
    if s.empty:
        return float('nan')
    return float(s.loc[s.abs().idxmax()])


def benefit_target(dataset):
    """Largest-magnitude ARI change vs. no removal, averaged over the label-free rankers
    (degree only for corporate)."""
    if dataset == 'corporate':
        d = pd.read_csv(CORP_CSV)
        base = d[d.strategy == 'baseline']['ARI'].mean()
        deg = d[d.strategy == 'degree']
        return _extreme(deg.groupby('pct')['ARI'].mean() - base)
    csv, col = RESULTS[dataset]
    d = pd.read_csv(csv).drop_duplicates([col, 'pct_removed'])
    piv = d.pivot_table(index='pct_removed', columns=col, values='ARI_U')
    cols = [r for r in LABEL_FREE_RANKERS if r in piv.columns]
    base = piv.loc[0.0, cols].mean()
    return _extreme((piv[cols] - base).mean(axis=1))


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return float('nan')
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def set_stranding(inc, set_list, part_list, dp, top_frac):
    """Remove the top_frac highest-degree parts; return (fraction of sets outside the
    giant component, number of components containing sets)."""
    core = set(core_parts_by_degree(inc, top_frac, dp))
    keep = [p for p in part_list if p not in core]
    p2i = {p: i for i, p in enumerate(keep)}
    s2i = {s: i for i, s in enumerate(set_list)}
    nS, nP = len(set_list), len(keep)
    r, c = [], []
    for s, ps in inc.items():
        si = s2i[s]
        for p in ps:
            j = p2i.get(p)
            if j is not None:
                r.append(si); c.append(nS + j)
    R = np.array(r + c); C = np.array(c + r)
    A = csr_matrix((np.ones(len(R)), (R, C)), shape=(nS + nP, nS + nP))
    _, lab = connected_components(A, directed=False)
    set_lab = lab[:nS]
    giant = Counter(lab).most_common(1)[0][0]
    strand = float((set_lab != giant).mean())
    n_set_comp = len(set(set_lab))
    return strand, n_set_comp


def features(dataset):
    data, _ = load(dataset, exclude_nonbuilding=(dataset == 'lego'))
    inc, set_list, part_list = data['incidence'], data['set_list'], data['part_list']
    _, dp = degrees(inc)
    set_sizes = np.array([len(p) for p in inc.values()])
    pdeg = np.array(list(dp.values()))
    core = set(core_parts_by_degree(inc, 0.01, dp))
    residual = np.array([sum(1 for p in ps if p not in core) for ps in inc.values() if ps])
    strand5, nsc5 = set_stranding(inc, set_list, part_list, dp, 0.05)
    strand2, _ = set_stranding(inc, set_list, part_list, dp, 0.02)
    _, nsc0 = set_stranding(inc, set_list, part_list, dp, 0.0)
    f = {
        'conc_top1': edge_concentration(inc, 0.01, dp),
        'conc_top5': edge_concentration(inc, 0.05, dp),
        'gini_partdeg': gini(pdeg),
        'r_cross_spearman': degree_assortativity(inc, None, dp)[1],
        'bundle_median': float(np.median(set_sizes)),
        'bundle_mean': float(set_sizes.mean()),
        'residual_median': float(np.median(residual)),
        'frac_deg1_parts': float((pdeg == 1).mean()),
        'set_strand_5pct': strand5,
        'set_strand_2pct': strand2,
        'setcomp_inflation_5pct': nsc5 / max(1, nsc0),
    }
    return f


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lf_part = pd.read_csv(LABELFREE_PART).set_index('dataset')['participation_labelfree'].to_dict()
    rows = []
    for ds in ['lego', 'mtg', 'newsgroups', 'recipes', 'coauthorship', 'protein', 'corporate']:
        f = features(ds)
        f['participation_labelfree'] = lf_part.get(ds, np.nan)
        f['dataset'] = ds
        f['benefit'] = benefit_target(ds)
        f['helps'] = ds in HELPS
        rows.append(f)
        print(f"  {ds:13s} benefit={f['benefit']:+.3f}  partic_LF={f['participation_labelfree']:.2f} "
              f"strand5={f['set_strand_5pct']:.2f} bundle_med={f['bundle_median']:.0f} "
              f"resid_med={f['residual_median']:.0f} conc1={f['conc_top1']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'features.csv', index=False)

    feat_cols = [c for c in df.columns if c not in ('dataset', 'benefit', 'helps')]
    corr = []
    for c in feat_cols:
        sp = df[c].corr(df['benefit'], method='spearman')
        pos = df[df.helps][c]; neg = df[~df.helps][c]
        separates = (pos.min() > neg.max()) or (pos.max() < neg.min())
        corr.append({'feature': c, 'spearman_benefit': sp,
                     'separates_pos_neg': bool(separates),
                     'pos_range': f"[{pos.min():.2f},{pos.max():.2f}]",
                     'neg_range': f"[{neg.min():.2f},{neg.max():.2f}]"})
    cdf = pd.DataFrame(corr).reindex(
        pd.DataFrame(corr)['spearman_benefit'].abs().sort_values(ascending=False).index)
    cdf.to_csv(OUT / 'correlations.csv', index=False)
    print("\n=== features ranked by |Spearman| with benefit (7 datasets) ===")
    print(cdf.to_string(index=False))

    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    order = cdf.iloc[::-1]
    colors = ['#16a085' if s else '#c0392b' for s in order['separates_pos_neg']]
    ax1.barh(order['feature'], order['spearman_benefit'].abs(), color=colors)
    ax1.set_xlabel('|Spearman| with removal benefit (7 datasets)')
    ax1.set_title('Label-free features ranked\n(green = separates the 3 +ve from 4 -ve)')
    ax1.grid(alpha=0.25, axis='x')
    ax2.axhspan(14, df['bundle_median'].max() * 1.4, xmin=0.55, color='#2ecc71', alpha=0.10)
    ax2.axvline(0.55, color='#999', ls='--', lw=1)
    ax2.axhline(14, color='#999', ls='--', lw=1)
    for _, r in df.iterrows():
        col = '#16a085' if r['helps'] else '#c0392b'
        ax2.scatter(r['participation_labelfree'], r['bundle_median'], s=150, color=col,
                    edgecolors='k', linewidths=0.7, zorder=3)
        ax2.annotate(r['dataset'], (r['participation_labelfree'], r['bundle_median']),
                     textcoords='offset points', xytext=(7, 4), fontsize=9.5)
    ax2.set_yscale('log')
    ax2.set_xlabel('core participation, label-free   (-> bridge) [axis 1]')
    ax2.set_ylabel('bundle size, median parts/container  (-> robust) [axis 2]')
    ax2.set_title('Two label-free axes classify all 7:\n'
                  'removal helps (green) iff BRIDGE core AND large bundles')
    ax2.grid(alpha=0.25, which='both')
    fig.tight_layout()
    fig.savefig(OUT / 'top_features.png', dpi=150, bbox_inches='tight')
    print(f"\nsaved {OUT}/top_features.png")


if __name__ == '__main__':
    main()
