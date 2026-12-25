import pandas as pd
import matplotlib.pyplot as plt

import style

ROOT = style.ROOT
PCT_MAX = 20
SWEEPS = {
    'lego': ('core_removal/output/lego_core_removal_filtered_lwcc_barber_lv', 'metric'),
    'newsgroups': ('newsgroups/output/ng_core_removal_barber_lv', 'ranker'),
    'mtg': ('mtg/output/mtg_core_removal_set_barber_lv', 'ranker'),
    'recipes': ('recipes/output/recipes_core_removal_barber_lv', 'ranker'),
    'coauthorship': ('coauthorship/output/coauth_core_removal_barber_lv', 'ranker'),
    'protein': ('protein/output/protein_core_removal_barber_lv', 'ranker'),
}
N_DIRECTORS = 503538.0


def curve(ds):
    """Degree-ranker removal curve up to PCT_MAX, with column d = ARI change from the no-removal baseline."""
    if ds == 'corporate':
        d = pd.read_csv(ROOT / 'corporate/output/degree_vs_bridge/results_barber_lv.csv')
        base = float(d[d.strategy == 'baseline'].ARI.mean())
        g = (d[d.strategy == 'degree'].assign(pct=lambda x: 100.0 * x['count'] / N_DIRECTORS)
             .groupby('pct')['ARI'].agg(['mean', 'std']).reset_index())
        g.columns = ['pct', 'ari', 'sd']
    else:
        base_dir, col = SWEEPS[ds]
        frames = [pd.read_csv(ROOT / base_dir / 'results.csv')]
        fine = ROOT / base_dir / 'results_fine.csv'
        if fine.exists():
            frames.append(pd.read_csv(fine))
        d = pd.concat(frames, ignore_index=True).rename(columns={col: 'ranker'})
        base = float(d[d.pct_removed == 0].ARI_U.mean())
        cols = {'pct_removed': 'pct', 'ARI_U': 'ari', 'ARI_U_std': 'sd'}
        have = [c for c in cols if c in d.columns]
        g = d[d.ranker == 'degree'][have].rename(columns=cols)
        if 'sd' not in g.columns:
            g['sd'] = float('nan')
    g = g[g.pct <= PCT_MAX + 0.5].sort_values('pct')
    if 0.0 not in g.pct.values:
        g = pd.concat([pd.DataFrame({'pct': [0.0], 'ari': [base], 'sd': [0.0]}), g])
    g['d'] = g.ari - base
    return g


def main():
    style.apply()
    fig, ax = plt.subplots(figsize=(style.FULL, 3.9))
    style.reference_line(ax, 0, 'h', ls='-', lw=0.8)
    for ds in style.NETWORK_ORDER:
        name = style.NETWORK_NAME[ds]
        c = style.NETWORK[name]
        g = curve(ds)
        sd = g['sd'].fillna(0.0)
        style.band(ax, g.pct, g.d - sd, g.d + sd, c)
        ax.plot(g.pct, g.d, color=c, lw=1.4, marker=style.NETWORK_MARKER[name], ms=3.5,
                mec='white', mew=0.4, label=name, zorder=3)
    style.reference_line(ax, 5, 'v', ls=':', lw=0.8)
    ax.annotate('5 %', xy=(5, 0), xytext=(5.4, ax.get_ylim()[0] + 0.01),
                fontsize=7, color=style.NEUTRAL)
    ax.set_xlabel('items removed by degree (% of item side)')
    ax.set_ylabel('change in ARI from baseline')
    ax.set_xlim(-0.4, PCT_MAX + 0.4)
    ax.set_xticks(range(0, PCT_MAX + 1, 5))
    fig.legend(ncol=4, loc='outside lower center')
    style.save(fig, 'fig_seven_networks_delta_ari')


if __name__ == '__main__':
    main()
