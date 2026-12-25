import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import BoundaryNorm, ListedColormap

import style

CSV = style.ROOT / 'synthetic/output/core_sweep_baseline_fine/baseline.csv'
MUS = [0.0, 0.2, 0.4]


def main():
    style.apply()
    b = pd.concat([pd.read_csv(CSV), pd.read_csv(CSV.parent / 'baseline_mu_0.4_0.5.csv')],
                  ignore_index=True)
    attaches = sorted(b['core_attach_frac'].unique())
    with_core = [a for a in attaches if a > 0]
    colours = style.diverging_lines(len(with_core))

    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 2.5), sharex=True, sharey=True)
    for ax, mu in zip(axes, MUS):
        sub = b[np.isclose(b.mu, mu)]
        ref = sub[sub.core_attach_frac == 0].sort_values('n_core_v')
        ax.plot(ref.n_core_v, ref.ARI_mean, color=style.NEUTRAL, ls='--', lw=1.0,
                label='no core', zorder=2)
        for col, att in zip(colours, with_core):
            line = sub[np.isclose(sub.core_attach_frac, att)].sort_values('n_core_v')
            ax.plot(line.n_core_v, line.ARI_mean, color=col, lw=1.4, zorder=3)
        ax.set_title(f'$\\mu$ = {mu:g}')
        ax.set_ylim(-0.03, 1.03)
    fig.supxlabel('planted core size (items)', fontsize=9)
    axes[0].set_ylabel('baseline ARI')
    axes[-1].legend(loc='upper right')

    cmap = ListedColormap(colours)
    edges = np.linspace(-0.5, len(with_core) - 0.5, len(with_core) + 1)
    sm = cm.ScalarMappable(cmap=cmap, norm=BoundaryNorm(edges, len(with_core)))
    cbar = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02, ticks=range(len(with_core)))
    cbar.ax.set_yticklabels([f'{a:.2f}' for a in with_core])
    cbar.set_label('core attachment fraction')
    cbar.outline.set_visible(False)
    style.save(fig, 'fig_lfr_core_hides_structure')


if __name__ == '__main__':
    main()
