import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
CUT = ROOT / 'core_removal/output/cutoff'
H = ROOT / 'core_removal/output/sbm_headtohead'
FIG = ROOT / 'plots/output/detector_comparison'
PCTS = (0.0, 5.0)
CRIT = CUT / 'criteria_real.csv'


def picks():
    """Cut-off pct per dataset (degree ranker, absQ_max criterion) from criteria_real.csv."""
    if not CRIT.exists():
        return {}
    d = pd.read_csv(CRIT)
    d = d[(d.ranker == 'degree') & (d.criterion == 'absQ_max')]
    return {r.dataset: float(r.pick) for r in d.itertuples()}


PICKS = picks()


def wanted(ds):
    """Removal levels to report: 0 %, 5 % and the dataset's cut-off pick."""
    return set(PCTS) | ({PICKS[ds]} if ds in PICKS else set())
MODEL_NAMES = {
    'flat_nodc': 'SBM, no degree correction',
    'flat_dc': 'degree-corrected SBM',
    'nested_dc': 'nested degree-corrected SBM',
}
ORDER = ['Barber-LV (bipartite modularity)', 'Infomap (bipartite flow)',
         'SBM, no degree correction', 'degree-corrected SBM',
         'nested degree-corrected SBM, level 0',
         'nested degree-corrected SBM, best level (oracle)',
         'Louvain on the weighted projection',
         'Louvain on the 1/(d-1)-weighted projection']
SHORT = {'Barber-LV (bipartite modularity)': 'Barber-LV',
         'Infomap (bipartite flow)': 'Infomap',
         'SBM, no degree correction': 'SBM, no deg. corr.',
         'degree-corrected SBM': 'DC-SBM',
         'nested degree-corrected SBM, level 0': 'nested DC-SBM, level 0',
         'nested degree-corrected SBM, best level (oracle)': 'nested DC-SBM, best level (oracle)',
         'Louvain on the weighted projection': 'Projection + Louvain',
         'Louvain on the 1/(d-1)-weighted projection': 'Projection (1/(d−1)) + Louvain'}
DS_NAMES = {'lego': 'LEGO', 'newsgroups': '20 Newsgroups', 'mtg': 'MTG', 'recipes': 'recipes',
            'coauthorship': 'co-authorship', 'protein': 'protein', 'corporate': 'corporate'}


def _read_all(files):
    frames = [pd.read_csv(f) for f in files if f.exists() and f.stat().st_size > 0]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def barber(ds):
    f = CUT / f'{ds}.csv'
    if not f.exists():
        return []
    d = pd.read_csv(f)
    d = d[d.ranker.isin(['baseline', 'degree']) & d.pct_removed.isin(wanted(ds))]
    return [dict(dataset=ds, detector='Barber-LV (bipartite modularity)', pct_removed=r.pct_removed,
                 ARI=r.ARI, ARI_sd=r.ARI_std, NMI=r.NMI, n_comm=r.n_comm, n_seeds=r.n_seeds,
                 label_free=True) for r in d.itertuples()]


def infomap(ds):
    if ds == 'lego':
        files = [H / 'infomap_results_lego_filtered.csv']
    else:
        files = [H / 'infomap_results.csv', H / 'infomap_results_b.csv',
                 H / 'infomap_results_picks.csv']
    d = _read_all(files)
    if d.empty:
        return []
    d = d[(d.dataset == ds) & d.pct_removed.isin(wanted(ds))].drop_duplicates(['dataset', 'pct_removed'])
    return [dict(dataset=ds, detector='Infomap (bipartite flow)', pct_removed=r.pct_removed,
                 ARI=r.ARI, ARI_sd=float('nan'), NMI=r.NMI, n_comm=r.n_modules, n_seeds=1,
                 label_free=True) for r in d.itertuples()]


def sbm(ds):
    """SBM rows at level 0; the nested model also gets a best-level row, which uses labels (oracle)."""
    d = _read_all(sorted(H.glob('sbm_variants*.csv')))
    if d.empty:
        return []
    d = d[(d.dataset == ds) & d.pct_removed.isin(wanted(ds))]
    rows = []
    for (model, pct), c in d.groupby(['model', 'pct_removed']):
        if model != 'nested_dc':
            l0 = c[c.level == 0]
            rows.append(dict(dataset=ds, detector=MODEL_NAMES[model], pct_removed=pct,
                             ARI=l0.ARI.mean(), ARI_sd=l0.ARI.std(ddof=0), NMI=l0.NMI.mean(),
                             n_comm=l0.n_blocks_sets.mean(), n_seeds=len(l0), label_free=True))
            continue
        l0 = c[c.level == 0]
        rows.append(dict(dataset=ds, detector=MODEL_NAMES[model] + ', level 0', pct_removed=pct,
                         ARI=l0.ARI.mean(), ARI_sd=l0.ARI.std(ddof=0), NMI=l0.NMI.mean(),
                         n_comm=l0.n_blocks_sets.mean(), n_seeds=len(l0), label_free=True))
        best = c.loc[c.groupby('seed').ARI.idxmax()]
        rows.append(dict(dataset=ds, detector=MODEL_NAMES[model] + ', best level (oracle)',
                         pct_removed=pct, ARI=best.ARI.mean(), ARI_sd=best.ARI.std(ddof=0),
                         NMI=best.NMI.mean(), n_comm=best.n_blocks_sets.mean(),
                         n_seeds=len(best), label_free=False,
                         best_level=best.level.mean(), n_levels=best.n_levels.mean()))
    return rows


def projection(ds, newman=False):
    """Louvain-on-projection rows; newman=True uses the 1/(d-1)-weighted projection."""
    d = _read_all(sorted(H.glob('projection_newman_results*.csv' if newman
                                else 'projection_results*.csv')))
    if d.empty:
        return []
    d = d[(d.dataset == ds) & d.pct_removed.isin(wanted(ds))]
    d = d.drop_duplicates(['dataset', 'pct_removed', 'seed'])
    name = ('Louvain on the 1/(d-1)-weighted projection' if newman
            else 'Louvain on the weighted projection')
    return [dict(dataset=ds, detector=name, pct_removed=pct,
                 ARI=c.ARI.mean(), ARI_sd=c.ARI.std(ddof=1) if len(c) > 1 else float('nan'),
                 NMI=c.NMI.mean(), n_comm=c.n_comm.mean(), n_seeds=len(c), label_free=True)
            for pct, c in d.groupby('pct_removed')]


def table(T, ds):
    lines = [f'{ds}: ARI / NMI of the set-side partition vs labels, no removal vs 5 % '
             'top-degree removal (same filtered graph)', '']
    lines.append(f'{"detector":<50s} {"ARI 0%":>8s} {"ARI 5%":>8s} {"dARI":>7s}  '
                 f'{"NMI 0%":>7s} {"NMI 5%":>7s}  {"n_comm 0%":>9s} {"n_comm 5%":>9s}  seeds')
    for det in ORDER:
        a = T[(T.dataset == ds) & (T.detector == det)]
        if len(a) == 0:
            continue
        r0 = a[a.pct_removed == 0.0]; r5 = a[a.pct_removed == 5.0]
        g = lambda r, col: (f'{r[col].iloc[0]:.3f}' if len(r) else '   -   ')
        gn = lambda r: (f'{r.n_comm.iloc[0]:.0f}' if len(r) else '-')
        dari = (f'{r5.ARI.iloc[0] - r0.ARI.iloc[0]:+.3f}' if len(r0) and len(r5) else '   -   ')
        lines.append(f'{det:<50s} {g(r0, "ARI"):>8s} {g(r5, "ARI"):>8s} {dari:>7s}  '
                     f'{g(r0, "NMI"):>7s} {g(r5, "NMI"):>7s}  {gn(r0):>9s} {gn(r5):>9s}  '
                     f'{int(a.n_seeds.max())}')
    return lines


def figure(T, ds):
    FIG.mkdir(parents=True, exist_ok=True)
    dets = [d for d in ORDER if d in set(T[T.dataset == ds].detector)]
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(dets) + 1.6))
    y = np.arange(len(dets))
    for k, (pct, col, lab) in enumerate([(0.0, '#9aa5b1', 'no removal'),
                                          (5.0, '#3568ab', '5 % removed')]):
        vals, errs = [], []
        for d in dets:
            r = T[(T.dataset == ds) & (T.detector == d) & (T.pct_removed == pct)]
            vals.append(r.ARI.iloc[0] if len(r) else np.nan)
            errs.append(r.ARI_sd.iloc[0] if len(r) and not np.isnan(r.ARI_sd.iloc[0]) else 0)
        ax.barh(y + (0.2 if k else -0.2), vals, height=0.38, xerr=errs, color=col, label=lab,
                error_kw=dict(lw=0.8, capsize=2))
    ax.set_yticks(y); ax.set_yticklabels(dets, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('ARI vs labels (object side)')
    ax.set_title(f'{ds}: ARI per detector, without and with 5 % core removal', fontsize=10)
    ax.grid(axis='x', color='0.9'); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    fig.tight_layout()
    fig.savefig(FIG / f'detector_comparison_{ds}.png', dpi=200)
    plt.close(fig)


def figure_all(T, datasets):
    FIG.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in datasets if d in set(T.dataset)]
    ncol = 4; nrow = int(np.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.9 * nrow), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    y = np.arange(len(ORDER))
    for i, ds in enumerate(datasets):
        ax = axes[i // ncol, i % ncol]
        for k, (pct, col, lab) in enumerate([(0.0, '#9aa5b1', 'no removal'),
                                              (5.0, '#3568ab', '5 % removed')]):
            vals, errs = [], []
            for d in ORDER:
                r = T[(T.dataset == ds) & (T.detector == d) & (T.pct_removed == pct)]
                vals.append(r.ARI.iloc[0] if len(r) else np.nan)
                errs.append(r.ARI_sd.iloc[0] if len(r) and not np.isnan(r.ARI_sd.iloc[0]) else 0)
            ax.barh(y + (0.2 if k else -0.2), vals, height=0.38, xerr=errs, color=col,
                    label=lab, error_kw=dict(lw=0.8, capsize=2))
        ax.set_title(DS_NAMES.get(ds, ds), fontsize=10)
        ax.grid(axis='x', color='0.9'); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        if i // ncol == nrow - 1 or i + ncol >= len(datasets):
            ax.set_xlabel('ARI vs labels (object side)', fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0, 0].set_yticks(y); axes[0, 0].set_yticklabels([SHORT[d] for d in ORDER], fontsize=8)
    axes[0, 0].invert_yaxis()
    for j in range(len(datasets), nrow * ncol):
        ax = axes[j // ncol, j % ncol]; ax.axis('off')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc='lower right', bbox_to_anchor=(0.97, 0.12))
    fig.suptitle('ARI per detector, without and with 5 % top-degree removal, per dataset',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / 'detector_comparison_all.png', dpi=200)
    plt.close(fig)


def figure_picks(T, datasets):
    FIG.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in datasets if d in set(T.dataset) and d in PICKS]
    dets = [d for d in ORDER if 'nested' not in d]
    ncol = 4; nrow = int(np.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    y = np.arange(len(dets))
    bars = [(lambda ds: 0.0, '#9aa5b1', 'no removal'),
            (lambda ds: 5.0, '#3568ab', '5 % removed'),
            (lambda ds: PICKS[ds], '#d08c2e', 'cut-off fraction removed')]
    for i, ds in enumerate(datasets):
        ax = axes[i // ncol, i % ncol]
        for k, (pf, col, lab) in enumerate(bars):
            pct = pf(ds)
            vals, errs = [], []
            for d in dets:
                r = T[(T.dataset == ds) & (T.detector == d) & (T.pct_removed == pct)]
                vals.append(r.ARI.iloc[0] if len(r) else np.nan)
                errs.append(r.ARI_sd.iloc[0] if len(r) and not np.isnan(r.ARI_sd.iloc[0]) else 0)
            ax.barh(y + (k - 1) * 0.27, vals, height=0.25, xerr=errs, color=col, label=lab,
                    error_kw=dict(lw=0.8, capsize=2))
        ax.set_title(f'{DS_NAMES.get(ds, ds)}, cut-off {PICKS[ds]:g} %', fontsize=10)
        ax.grid(axis='x', color='0.9'); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        if i // ncol == nrow - 1 or i + ncol >= len(datasets):
            ax.set_xlabel('ARI vs labels (object side)', fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0, 0].set_yticks(y); axes[0, 0].set_yticklabels([SHORT[d] for d in dets], fontsize=8)
    axes[0, 0].invert_yaxis()
    for j in range(len(datasets), nrow * ncol):
        ax = axes[j // ncol, j % ncol]; ax.axis('off')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc='lower right', bbox_to_anchor=(0.97, 0.12))
    fig.suptitle('ARI per detector: no removal, 5 % removed, and removal at the cut-off '
                 'fraction of each dataset', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / 'detector_comparison_picks.png', dpi=200)
    plt.close(fig)


def markdown_picks(T, datasets):
    datasets = [d for d in datasets if d in set(T.dataset) and d in PICKS]
    dets = [d for d in ORDER if 'nested' not in d]
    hdr = '| detector | ' + ' | '.join(f'{DS_NAMES.get(d, d)} (pick {PICKS[d]:g} %)' for d in datasets) + ' |'
    sep = '|---|' + '|'.join(['---'] * len(datasets)) + '|'
    out = []
    for col, title, fmt in [('ARI', 'ARI, no removal -> 5 % -> cut-off pick (mean over seeds)', '{:.3f}'),
                            ('NMI', 'NMI, no removal -> 5 % -> cut-off pick', '{:.3f}'),
                            ('n_comm', 'Set-side groups, no removal -> 5 % -> cut-off pick', '{:.0f}')]:
        out += [f'**{title}**', '', hdr, sep]
        for det in dets:
            cells = []
            for ds in datasets:
                a = T[(T.dataset == ds) & (T.detector == det)]
                vals = []
                for pct in (0.0, 5.0, PICKS[ds]):
                    r = a[a.pct_removed == pct]
                    vals.append(fmt.format(r[col].iloc[0]) if len(r) else '-')
                cells.append(' -> '.join(vals))
            out.append(f'| {SHORT[det]} | ' + ' | '.join(cells) + ' |')
        out.append('')
    (H / 'detector_comparison_picks.md').write_text('\n'.join(out) + '\n')
    return out


def _cell(T, ds, det, col, fmt='{:.3f}'):
    """Markdown cell 'value at 0 % -> value at 5 %' ('-' if either is missing)."""
    a = T[(T.dataset == ds) & (T.detector == det)]
    r0 = a[a.pct_removed == 0.0]; r5 = a[a.pct_removed == 5.0]
    if not len(r0) or not len(r5):
        return '-'
    return fmt.format(r0[col].iloc[0]) + ' -> ' + fmt.format(r5[col].iloc[0])


def markdown(T, datasets):
    datasets = [d for d in datasets if d in set(T.dataset)]
    hdr = '| detector | ' + ' | '.join(DS_NAMES.get(d, d) for d in datasets) + ' |'
    sep = '|---|' + '|'.join(['---'] * len(datasets)) + '|'
    out = []
    for col, title in [('ARI', 'ARI, no removal -> 5 % removed (mean over seeds)'),
                       ('NMI', 'NMI, no removal -> 5 % removed (mean over seeds)')]:
        out += [f'**{title}**', '', hdr, sep]
        for det in ORDER:
            out.append(f'| {SHORT[det]} | ' + ' | '.join(_cell(T, ds, det, col) for ds in datasets) + ' |')
        out.append('')
    out += ['**ARI sd over seeds, no removal / 5 % removed** (Infomap: 1 seed)', '', hdr, sep]
    for det in ORDER:
        cells = []
        for ds in datasets:
            a = T[(T.dataset == ds) & (T.detector == det)]
            r0 = a[a.pct_removed == 0.0]; r5 = a[a.pct_removed == 5.0]
            if not len(r0) or not len(r5) or np.isnan(r0.ARI_sd.iloc[0]):
                cells.append('-')
            else:
                cells.append(f'{r0.ARI_sd.iloc[0]:.3f} / {r5.ARI_sd.iloc[0]:.3f} (n={int(r0.n_seeds.iloc[0])})')
        out.append(f'| {SHORT[det]} | ' + ' | '.join(cells) + ' |')
    out.append('')
    out += ['**Set-side groups, no removal -> 5 % removed** (labels: number of classes)', '', hdr, sep]
    for det in ORDER:
        out.append(f'| {SHORT[det]} | ' + ' | '.join(_cell(T, ds, det, 'n_comm', '{:.0f}') for ds in datasets) + ' |')
    out.append('')
    d = _read_all(sorted(H.glob('sbm_variants*.csv')))
    if not d.empty:
        d = d[d.level == 0].groupby(['dataset', 'pct_removed']).first()
        out += ['**Graph context at 5 % top-degree removal** (from the exported graphs)', '',
                '| dataset | sets | items | edges | items removed | edges removed | edges per set after removal |',
                '|---|---|---|---|---|---|---|']
        for ds in datasets:
            if (ds, 0.0) in d.index and (ds, 5.0) in d.index:
                a, b = d.loc[(ds, 0.0)], d.loc[(ds, 5.0)]
                out.append(f'| {DS_NAMES.get(ds, ds)} | {a.n_sets:,} | {a.n_parts_kept:,} | {a.n_edges_kept:,} | '
                           f'{b.n_removed:,} | {100 * (1 - b.n_edges_kept / a.n_edges_kept):.0f} % | '
                           f'{b.n_edges_kept / b.n_sets:.1f} (was {a.n_edges_kept / a.n_sets:.1f}) |')
        out.append('')
    (H / 'detector_comparison.md').write_text('\n'.join(out) + '\n')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='lego')
    args = ap.parse_args()
    datasets = [x.strip() for x in args.datasets.split(',')]
    rows = []
    for ds in datasets:
        rows += barber(ds) + infomap(ds) + sbm(ds) + projection(ds) + projection(ds, newman=True)
    T = pd.DataFrame(rows)
    T.to_csv(H / 'detector_comparison.csv', index=False)
    lines = []
    for ds in T.dataset.unique():
        lines += table(T, ds) + ['']
        figure(T, ds)
    (H / 'detector_comparison.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    if len(T.dataset.unique()) > 1:
        figure_all(T, datasets)
        print('\n'.join(markdown(T, datasets)))
        figure_picks(T, datasets)
        print('\n'.join(markdown_picks(T, datasets)))


if __name__ == '__main__':
    main()
