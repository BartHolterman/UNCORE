import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import style

PD = style.ROOT / 'synthetic/output/phase_diagram'


def grids():
    cp = pd.read_csv(PD / 'concentration_participation_hi.csv')
    conc = cp.groupby('pi_core').concentration.mean().round(2)
    piv = cp.pivot_table(index='pi_core', columns='p_bridge', values='benefit')
    piv.index = [conc[i] for i in piv.index]
    piv = piv.sort_index(ascending=False)
    bo = pd.read_csv(PD / 'bundle_overlap.csv')
    piv2 = bo.pivot_table(index='overlap', columns='bundle_size',
                          values='benefit').sort_index(ascending=False)
    return [(piv, 'attachment parameter $b$', 'core concentration', '{:g}', '{:.2f}'),
            (piv2, 'bundle size', 'overlap $\\omega$', '{:g}', '{:g}')]


def main():
    style.apply()
    panels = grids()
    lim = max(float(np.nanmax(np.abs(p[0].values))) for p in panels)
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL, 2.9))
    for ax, (piv, xlabel, ylabel, xfmt, yfmt) in zip(axes, panels):
        im = ax.imshow(piv.values, cmap=style.DIVERGING, vmin=-lim, vmax=lim, aspect='auto')
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=6.5,
                        color=style.text_on(im.cmap(im.norm(v))))
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels([xfmt.format(c) for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels([yfmt.format(v) for v in piv.index])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label('change in ARI')
    cb.outline.set_visible(False)
    style.save(fig, 'fig_heatmaps_bundle_mixing_participation_concentration')


if __name__ == '__main__':
    main()
