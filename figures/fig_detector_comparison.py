import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import style

T_CSV = style.ROOT / 'core_removal/output/sbm_headtohead/detector_comparison.csv'
CRIT = style.ROOT / 'core_removal/output/cutoff/criteria_real.csv'
DETS = ['Barber-LV (bipartite modularity)', 'Infomap (bipartite flow)',
        'SBM, no degree correction', 'degree-corrected SBM',
        'Louvain on the weighted projection']
SHORT = {'Barber-LV (bipartite modularity)': 'Barber-LV',
         'Infomap (bipartite flow)': 'Infomap',
         'SBM, no degree correction': 'SBM, no deg. corr.',
         'degree-corrected SBM': 'DC-SBM',
         'Louvain on the weighted projection': 'Projection + Louvain'}


def picks():
    """Removal % picked per dataset by the absQ_max criterion for the degree ranker."""
    d = pd.read_csv(CRIT)
    d = d[(d.ranker == 'degree') & (d.criterion == 'absQ_max')]
    return {r.dataset: float(r.pick) for r in d.itertuples()}


def main():
    style.apply()
    T = pd.read_csv(T_CSV)
    PICKS = picks()
    datasets = [d for d in style.NETWORK_ORDER if d in set(T.dataset) and d in PICKS]
    ncol = 4
    nrow = int(np.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(style.FULL, 1.8 * nrow),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    y = np.arange(len(DETS))
    bars = [(lambda ds: 0.0, style.BEFORE, 'no removal'),
            (lambda ds: 5.0, style.AFTER, '5 % removed'),
            (lambda ds: PICKS[ds], style.THIRD, 'cut-off %\nremoved')]
    for i, ds in enumerate(datasets):
        ax = axes[i // ncol, i % ncol]
        for k, (pf, col, lab) in enumerate(bars):
            pct = pf(ds)
            vals, errs = [], []
            for det in DETS:
                r = T[(T.dataset == ds) & (T.detector == det) & (T.pct_removed == pct)]
                vals.append(r.ARI.iloc[0] if len(r) else np.nan)
                errs.append(r.ARI_sd.iloc[0] if len(r) and not np.isnan(r.ARI_sd.iloc[0]) else 0)
            ax.barh(y + (k - 1) * 0.27, vals, height=0.25, xerr=errs, color=col, label=lab,
                    error_kw=dict(lw=0.6, capsize=1.5, ecolor=style.NEUTRAL), zorder=3)
        ax.set_title(f'{style.NETWORK_NAME[ds]}\ncut-off {PICKS[ds]:g} %')
        ax.grid(axis='y', visible=False)
    n_last = len(datasets) - (nrow - 1) * ncol
    axes[-1, (n_last - 1) // 2].set_xlabel('ARI')
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([SHORT[d] for d in DETS])
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlim(0, 0.52)
    axes[0, 0].set_xticks([0, 0.2, 0.4])
    for j in range(len(datasets), nrow * ncol):
        ax = axes[j // ncol, j % ncol]
        ax.axis('off')
    h, l = axes[0, 0].get_legend_handles_labels()
    spare = axes[-1, -1] if len(datasets) < nrow * ncol else None
    if spare is not None:
        spare.legend(h, l, loc='center')
    else:
        fig.legend(h, l, loc='outside lower center', ncol=3)
    style.save(fig, 'fig_detector_comparison')


if __name__ == '__main__':
    main()
