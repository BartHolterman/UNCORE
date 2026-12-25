import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import style

SRC = style.ROOT / 'core_removal/output/core_vs_periphery'
CUT = style.ROOT / 'core_removal/output/cutoff'
LABEL_NAMES = {'primary': '', 'leaf_theme': 'leaf theme', 'decade': 'decade',
               'top_group': 'top group', 'sector': 'sector', 'continent': 'continent',
               'color': 'color'}
PRIMARY = {'lego': 'theme', 'newsgroups': 'newsgroup', 'mtg': 'set', 'recipes': 'cuisine',
           'coauthorship': 'category', 'protein': 'compartment', 'corporate': 'country',
           'movielens': 'genre', 'pollinators': 'plant family', 'sider': 'ATC group',
           'airports': 'country', 'debian': 'section'}
SHORT = {'newsgroups newsgroup': '20NG newsgroup', 'newsgroups top group': '20NG top group'}
OFFSETS = {'mtg set': (5, 3), '20NG newsgroup': (5, 5), 'sider ATC group': (4, 7),
           'lego leaf theme': (5, 11), 'movielens genre': (5, -9), 'protein compartment': (6, 9),
           'corporate sector': (10, 4), 'coauthorship category': (10, -4),
           'corporate country': (-4, -3, 'right')}
PLACED = {'pollinators plant family': (0.25, 0.03)}


def name(ds, lab):
    n = f'{ds} {PRIMARY.get(ds, "label") if lab == "primary" else LABEL_NAMES.get(lab, lab)}'
    return SHORT.get(n, n)


def delta_at_5(ds, lab):
    """ARI change after removing the top 5% of parts by degree, or None if the cutoff results are missing."""
    f = CUT / (f'{ds}.csv' if lab == 'primary' else f'{ds}_{lab}.csv')
    if not f.exists():
        return None
    d = pd.read_csv(f)
    base = d[d.ranker == 'baseline'].ARI
    at5 = d[(d.ranker == 'degree') & np.isclose(d.pct_removed, 5.0)].ARI
    if base.empty or at5.empty:
        return None
    return float(at5.iloc[0] - base.iloc[0])


def main():
    style.apply()
    L = pd.read_csv(SRC / 'core_vs_periphery_labels.csv')
    d = L[(L.graph != 'full') & (L.level.astype(str) == '5')]
    w = d.pivot_table(index=['dataset', 'label'], columns='graph', values='ARI').reset_index()
    w['delta'] = [delta_at_5(ds, lab) for ds, lab in zip(w.dataset, w.label)]
    skipped = w[w.delta.isna()]
    w = w.dropna(subset=['delta'])

    fig, ax = plt.subplots(figsize=(style.HALF, style.HALF + 0.15))
    lim = max(0.5, float(w[['core', 'periphery']].max().max()) * 1.1)
    ax.plot([0, lim], [0, lim], color=style.NEUTRAL, lw=0.8, ls='--', zorder=1)
    for sign, colour, marker, lbl in [(1, style.BEFORE, 'o', 'removal helps'),
                                      (-1, style.AFTER, 'v', 'removal hurts')]:
        g = w[np.sign(w.delta) == sign]
        ax.scatter(g.core, g.periphery, s=18, color=colour, marker=marker, edgecolors='white',
                   linewidths=0.4, zorder=3, label=lbl)
    for _, r in w.iterrows():
        nm = name(r.dataset, r.label)
        leader = dict(arrowstyle='-', lw=0.4, color=style.NEUTRAL, shrinkA=0, shrinkB=2)
        if nm in PLACED:
            ax.annotate(nm, (r.core, r.periphery), fontsize=6, xytext=PLACED[nm],
                        textcoords='data', ha='left', va='center', arrowprops=leader)
            continue
        dx, dy, *ha = OFFSETS.get(nm, (4, 2))
        far = abs(dy) > 5 or abs(dx) > 6
        ax.annotate(nm, (r.core, r.periphery), fontsize=6, xytext=(dx, dy),
                    textcoords='offset points', ha=(ha[0] if ha else 'left'),
                    arrowprops=(leader if far else None))
    ax.set_xlim(-0.01, lim)
    ax.set_ylim(-0.02, lim)
    ax.set_xlabel('ARI with the core-only partition')
    ax.set_ylabel('ARI with the periphery-only partition')
    ax.legend(loc='upper left')
    style.save(fig, 'fig_core_vs_periphery_scatter')
    if not skipped.empty:
        print('no sweep, left out:', [name(a, b) for a, b in zip(skipped.dataset, skipped.label)])


if __name__ == '__main__':
    main()
