import pandas as pd
import matplotlib.pyplot as plt

import style

SRC = style.ROOT / 'core_removal/output/cutoff'
PCT_MAX = 20


def curve(ds):
    d = pd.read_csv(SRC / f'{ds}.csv')
    c = d[d.ranker.isin(['baseline', 'degree'])].sort_values('pct_removed')
    return c[c.pct_removed <= PCT_MAX]


ROWS = [['lego', 'newsgroups', 'mtg'],
        ['recipes', 'coauthorship', 'protein', 'corporate']]
PER_ROW = max(len(r) for r in ROWS)


def main():
    style.apply()
    blocks = [[ds for ds in row if (SRC / f'{ds}.csv').exists()] for row in ROWS]
    have = [ds for blk in blocks for ds in blk]
    mosaic = []
    for blk in blocks:
        pad = ['.'] * (PER_ROW - len(blk))
        mosaic.append([f'ari_{ds}' for ds in blk] + pad)
        mosaic.append([f'q_{ds}' for ds in blk] + pad)
    fig, ax = plt.subplot_mosaic(mosaic, figsize=(style.FULL, 2.75 * len(blocks)))
    for blk in blocks:
        for j, ds in enumerate(blk):
            c = curve(ds)
            top, bot = ax[f'ari_{ds}'], ax[f'q_{ds}']
            style.band(top, c.pct_removed, c.ARI - c.ARI_std, c.ARI + c.ARI_std, style.BEFORE)
            top.plot(c.pct_removed, c.ARI, color=style.BEFORE, lw=1.2, marker='o', ms=2.6,
                     mec='white', mew=0.3, label='ARI', zorder=3)
            style.band(bot, c.pct_removed, c.abs_Q - c.Q_config_std,
                       c.abs_Q + c.Q_config_std, style.THIRD)
            bot.plot(c.pct_removed, c.abs_Q, color=style.THIRD, lw=1.2, marker='D', ms=2.4,
                     mec='white', mew=0.3, label='$Q_B - Q_\\mathrm{config}$', zorder=3)
            pick = float(c.pct_removed.to_numpy()[int(c.abs_Q.to_numpy().argmax())])
            for a in (top, bot):
                style.reference_line(a, pick, 'v', ls=':', lw=0.8,
                                     label=('argmax\n$Q_B - Q_\\mathrm{config}$'
                                            if a is bot else None))
                a.set_xlim(-0.6, PCT_MAX + 0.6)
                a.set_xticks([0, 5, 10, 15, 20])
            top.set_title(style.NETWORK_NAME[ds])
            top.tick_params(labelbottom=False)
            if j == 0:
                top.set_ylabel('ARI')
                bot.set_ylabel('$Q_B - Q_\\mathrm{config}$')
    fig.supxlabel('items removed by degree (% of item side)', fontsize=9)
    first = have[0]
    h0, l0 = ax[f'ari_{first}'].get_legend_handles_labels()
    h1, l1 = ax[f'q_{first}'].get_legend_handles_labels()
    short = next((blk for blk in blocks if len(blk) < PER_ROW), None)
    full = next((blk for blk in blocks if len(blk) == PER_ROW), None)
    if short and full:
        fig.draw_without_rendering()
        x0 = ax[f'ari_{full[len(short)]}'].get_position().x0
        y0 = ax[f'q_{short[0]}'].get_position().y0
        y1 = ax[f'ari_{short[0]}'].get_position().y1
        leg = fig.legend(h0 + h1, l0 + l1, loc='center left', handlelength=1.6,
                         borderaxespad=0, bbox_to_anchor=(x0, y0, 1 - x0, y1 - y0))
        leg.set_in_layout(False)
    else:
        fig.legend(h0 + h1, l0 + l1, ncol=3, loc='outside lower center')
    style.save(fig, 'fig_appendix_ari_and_corrected_modularity')


if __name__ == '__main__':
    main()
