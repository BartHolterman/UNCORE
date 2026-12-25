import pandas as pd
import matplotlib.pyplot as plt

import style

CSV = style.ROOT / 'core_removal/output/lego_core_removal_filtered_lwcc_barber_lv/results.csv'
PCT_MAX = 30


def main():
    style.apply()
    d = pd.concat([pd.read_csv(CSV), pd.read_csv(CSV.parent / 'results_fine.csv')],
                  ignore_index=True)
    d = d[d.pct_removed <= PCT_MAX]

    fig, ax = plt.subplots(figsize=(style.FULL, 3.4))
    for name in style.LABEL_FREE_RANKERS:
        s = d[d.metric == name].sort_values('pct_removed')
        c = style.RANKER[name]
        style.band(ax, s.pct_removed, s.ARI_U - s.ARI_U_std, s.ARI_U + s.ARI_U_std, c)
        ax.plot(s.pct_removed, s.ARI_U, color=c, lw=1.4, label=name,
                marker=style.RANKER_MARKER[name], ms=3.5, mec='white', mew=0.4, zorder=3)
    for col, key in style.LABEL_AWARE.items():
        s = d[d.metric == col].sort_values('pct_removed')
        c = style.RANKER[key]
        style.band(ax, s.pct_removed, s.ARI_U - s.ARI_U_std, s.ARI_U + s.ARI_U_std, c)
        ax.plot(s.pct_removed, s.ARI_U, color=c, lw=1.4, ls=style.LABEL_AWARE_LS,
                label=f'{key} (label-aware)', zorder=3)
    r = pd.read_csv(CSV.parent / 'random_results.csv')
    r = r[r.pct_removed <= PCT_MAX].sort_values('pct_removed')
    style.band(ax, r.pct_removed, r.ARI_U - r.ARI_U_std, r.ARI_U + r.ARI_U_std, style.NEUTRAL)
    ax.plot(r.pct_removed, r.ARI_U, color=style.NEUTRAL, lw=1.2, ls='--',
            label='random removal', zorder=2)

    ax.set_xlabel('items removed (% of item side)')
    ax.set_ylabel('ARI')
    ax.set_xlim(-0.5, PCT_MAX + 0.5)
    ax.set_xticks(range(0, PCT_MAX + 1, 5))
    ax.set_xticks(range(0, PCT_MAX + 1, 1), minor=True)
    ax.set_ylim(-0.018, 0.66)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.legend(ncol=1, loc='upper right', handlelength=2.2)
    style.save(fig, 'fig_lego_removal_curves')


if __name__ == '__main__':
    main()
