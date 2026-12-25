import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

import style

QB = style.ROOT / 'core_removal/output/qb_sweep'


def degree_rows(ds):
    d = pd.read_csv(QB / f'{ds}.csv')
    base = d[d.ranker == 'baseline']
    deg = d[d.ranker == 'degree'].sort_values('pct_removed')
    return pd.concat([base, deg], ignore_index=True).sort_values('pct_removed')


def main():
    style.apply()
    rows = []
    for ds in style.NETWORK_ORDER:
        d = degree_rows(ds)
        rows.append((style.NETWORK_NAME[ds], spearmanr(d.ARI, d.Q_B).statistic,
                     spearmanr(d.ARI, d.abs_Q).statistic))
    y = np.arange(len(rows))[::-1]
    h = 0.36
    fig, ax = plt.subplots(figsize=(style.FULL, 2.3))
    ax.barh(y + h / 2, [r[1] for r in rows], h, color=style.AFTER, label='raw $Q_B$')
    ax.barh(y - h / 2, [r[2] for r in rows], h, color=style.BEFORE,
            label='$Q_B - Q_\\mathrm{config}$')
    ax.axvline(0, color=style.NEUTRAL, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel('rank correlation with ARI across removal levels')
    ax.set_xlim(-1.08, 1.08)
    ax.grid(axis='y', visible=False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.legend(loc='outside right center')
    style.save(fig, 'fig_rank_correlation_modularity_ari')


if __name__ == '__main__':
    main()
