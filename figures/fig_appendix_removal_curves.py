import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import style

ROOT = style.ROOT
PCT_MAX = 30
SWEEPS = {
    'newsgroups': 'newsgroups/output/ng_core_removal_barber_lv',
    'mtg': 'mtg/output/mtg_core_removal_set_barber_lv',
    'recipes': 'recipes/output/recipes_core_removal_barber_lv',
    'coauthorship': 'coauthorship/output/coauth_core_removal_barber_lv',
    'protein': 'protein/output/protein_core_removal_barber_lv',
}
CORP = ROOT / 'corporate/output/degree_vs_bridge'
CORP_FILES = ['results_barber_lv.csv', 'results_rankers_barber_lv.csv',
              'results_rankers_betweenness.csv', 'results_rankers_entropy_barber_lv.csv']
LABEL_AWARE_FILE = 'results_labelaware.csv'
RANDOM_FILE = 'results_random.csv'
RANDOM = 'random'
N_DIRECTORS = 503538.0
DRAW_CORPORATE_BASELINE = True
NETWORKS = ['newsgroups', 'mtg', 'recipes', 'coauthorship', 'protein', 'corporate']
NROW, NCOL = 3, 2
PANEL_H = 2.1
LEGEND_H = 1.0
RANKERS = style.LABEL_FREE_RANKERS + list(style.LABEL_AWARE) + [RANDOM]


def curves(ds):
    """Per-ranker ARI curves {ranker: DataFrame(pct, ari, sd)} up to PCT_MAX; corporate counts become % of directors."""
    out = {}
    if ds == 'corporate':
        d = pd.concat([pd.read_csv(CORP / f) for f in CORP_FILES if (CORP / f).exists()],
                      ignore_index=True)
        d['pct'] = 100.0 * d['count'] / N_DIRECTORS
        base = d[d.strategy == 'baseline']
        for r in RANKERS:
            s = d[d.strategy == r]
            if s.empty:
                continue
            g = s.groupby('pct')['ARI'].agg(['mean', 'std']).reset_index()
            g.columns = ['pct', 'ari', 'sd']
            if DRAW_CORPORATE_BASELINE:
                b = base[base.seed.isin(s.seed.unique())].ARI
                g = pd.concat([pd.DataFrame({'pct': [0.0], 'ari': [b.mean()], 'sd': [b.std()]}), g])
            out[r] = g
    else:
        base_dir = ROOT / SWEEPS[ds]
        frames = [pd.read_csv(base_dir / 'results.csv')]
        for extra in ('results_fine.csv', LABEL_AWARE_FILE, RANDOM_FILE):
            if (base_dir / extra).exists():
                frames.append(pd.read_csv(base_dir / extra))
        d = pd.concat(frames, ignore_index=True)
        if 'ARI_U_std' not in d.columns:
            d['ARI_U_std'] = np.nan
        for r in RANKERS:
            s = d[d.ranker == r]
            if s.empty:
                continue
            out[r] = pd.DataFrame({'pct': s.pct_removed, 'ari': s.ARI_U, 'sd': s.ARI_U_std})
    return {r: g[g.pct <= PCT_MAX + 0.5].sort_values('pct').reset_index(drop=True)
            for r, g in out.items()}


def main():
    style.apply()
    fig, axes = plt.subplots(NROW, NCOL, sharex=True,
                             figsize=(style.FULL, NROW * PANEL_H + LEGEND_H))
    for k, ds in enumerate(NETWORKS):
        ax = axes[k // NCOL, k % NCOL]
        cs = curves(ds)
        for r in style.LABEL_FREE_RANKERS:
            g, c = cs[r], style.RANKER[r]
            style.band(ax, g.pct, g.ari - g.sd, g.ari + g.sd, c)
            ax.plot(g.pct, g.ari, color=c, lw=1.2, label=r, marker=style.RANKER_MARKER[r],
                    ms=3.0, mec='white', mew=0.4, zorder=3)
        for col, key in style.LABEL_AWARE.items():
            if col not in cs:
                continue
            g, c = cs[col], style.RANKER[key]
            style.band(ax, g.pct, g.ari - g.sd, g.ari + g.sd, c)
            ax.plot(g.pct, g.ari, color=c, lw=1.2, ls=style.LABEL_AWARE_LS,
                    label=f'{key} (label-aware)', zorder=3)
        if RANDOM in cs:
            g = cs[RANDOM]
            style.band(ax, g.pct, g.ari - g.sd, g.ari + g.sd, style.NEUTRAL)
            ax.plot(g.pct, g.ari, color=style.NEUTRAL, lw=1.2, ls='--',
                    label='random removal', zorder=2)
        ax.set_title(style.NETWORK_NAME[ds])
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, -0.03 * hi), hi)
        if k % NCOL == 0:
            ax.set_ylabel('ARI')
    axes[0, 0].set_xlim(-0.5, PCT_MAX + 0.5)
    axes[0, 0].set_xticks(range(0, PCT_MAX + 1, 5))
    axes[0, 0].set_xticks(range(0, PCT_MAX + 1, 1), minor=True)
    h, l = [], []
    for ax in axes.flat:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            if l_ not in l:
                h.append(h_); l.append(l_)
    leg = fig.legend(h, l, ncol=4, loc='lower center', handlelength=2.2, borderaxespad=0.3)
    leg.set_in_layout(False)
    fig.draw_without_rendering()
    to_fig = fig.transFigure.inverted().transform_bbox
    lab = fig.supxlabel('items removed (% of item side)', fontsize=9,
                        y=to_fig(leg.get_window_extent()).y1 + 0.008, va='bottom')
    lab.set_in_layout(False)
    fig.draw_without_rendering()
    strip = to_fig(lab.get_window_extent()).y1 + 0.004
    fig.get_layout_engine().set(rect=(0, strip, 1, 1 - strip))
    style.save(fig, 'fig_appendix_removal_curves')


if __name__ == '__main__':
    main()
