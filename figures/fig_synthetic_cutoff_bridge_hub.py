import pandas as pd
import matplotlib.pyplot as plt

import style

SYN = style.ROOT / 'synthetic/output/cutoff'
FILES = [('synthetic_curves.csv', 'bridge core ($b$ = 1)'),
         ('synthetic_curves_hub.csv', 'hub core ($b$ = 0)')]
ROWS = [('ARI', 'ARI vs planted partition'), ('abs_Q', '$Q_B - Q_\\mathrm{config}$')]


def main():
    style.apply()
    frames = {fn: pd.read_csv(SYN / fn) for fn, _ in FILES}
    fracs = sorted(set().union(*[set(f.core_frac_planted.unique()) for f in frames.values()]))
    colour = dict(zip(fracs, style.diverging_lines(len(fracs))))

    fig, axes = plt.subplots(2, 2, figsize=(style.FULL, 4.2), sharex=True, sharey='row')
    for j, (fn, title) in enumerate(FILES):
        d = frames[fn]
        for i, (col, ylab) in enumerate(ROWS):
            ax = axes[i, j]
            for cf, c in d.groupby('core_frac_planted'):
                g = c.groupby('pct_removed')[col].mean().rename('mean').reset_index()
                rep_sd = (c.groupby(['pct_removed', 'bundle_size', 'overlap'])[col].std()
                          .groupby('pct_removed').mean())
                g['std'] = g.pct_removed.map(rep_sd).fillna(0.0)
                style.band(ax, g.pct_removed, g['mean'] - g['std'], g['mean'] + g['std'],
                           colour[cf])
                ax.plot(g.pct_removed, g['mean'], color=colour[cf], lw=1.4,
                        label=f'{100 * cf:g} %', zorder=3)
            ax.set_xlim(0, 25)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 1:
                ax.set_xlabel('items removed by degree (% of item side)')
    axes[0, 0].legend(title='planted core', ncol=2, loc='upper right')
    style.save(fig, 'fig_synthetic_cutoff_bridge_hub')


if __name__ == '__main__':
    main()
