import pandas as pd
import matplotlib.pyplot as plt

import style

SRC = style.ROOT / 'core_removal/output/cutoff'
PANELS = [('MTG', [('mtg', 'set label', style.BEFORE), ('mtg_color', 'color label', style.AFTER)]),
          ('LEGO', [('lego', 'theme label', style.BEFORE), ('lego_decade', 'decade label', style.AFTER)])]
PCT_MAX = 20


def curve(stem):
    df = pd.read_csv(SRC / f'{stem}.csv')
    df = df[df.ranker.isin(['baseline', 'degree'])].sort_values('pct_removed')
    return df[df.pct_removed <= PCT_MAX]


def main():
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL, 2.7), sharey=True)
    for ax, (name, cs) in zip(axes, PANELS):
        for stem, label, col in cs:
            c = curve(stem)
            style.band(ax, c.pct_removed, c.ARI - c.ARI_std, c.ARI + c.ARI_std, col)
            ax.plot(c.pct_removed, c.ARI, color=col, lw=1.4, marker='o', ms=3, mec='white',
                    mew=0.4, label=label, zorder=3)
        ax.set_title(name)
        ax.set_xlabel('items removed by degree (% of item side)')
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.legend(loc='best')
    axes[0].set_ylabel('ARI')
    axes[0].set_ylim(bottom=0)
    style.save(fig, 'fig_two_groupings_mtg_lego')


if __name__ == '__main__':
    main()
