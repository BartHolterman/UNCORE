from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / 'figures' / 'final'

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
             "#E69F00", "#56B4E9", "#F0E442", "#000000"]

NETWORK = {
    "LEGO":          "#0072B2",
    "20 Newsgroups": "#D55E00",
    "MTG":           "#009E73",
    "Recipes":       "#CC79A7",
    "Co-authorship": "#E69F00",
    "Protein":       "#56B4E9",
    "Corporate":     "#000000",
}
NETWORK_NAME = {'lego': 'LEGO', 'newsgroups': '20 Newsgroups', 'mtg': 'MTG',
                'recipes': 'Recipes', 'coauthorship': 'Co-authorship',
                'protein': 'Protein', 'corporate': 'Corporate'}
NETWORK_ORDER = ['lego', 'newsgroups', 'mtg', 'recipes', 'coauthorship', 'protein',
                 'corporate']
NETWORK_MARKER = {'LEGO': 'o', '20 Newsgroups': '^', 'MTG': 's', 'Recipes': 'D',
                  'Co-authorship': 'P', 'Protein': 'v', 'Corporate': 'X'}

RANKER = {
    "degree":        "#0072B2",
    "k_shell":       "#D55E00",
    "peer_ratio":    "#009E73",
    "nestedness":    "#CC79A7",
    "betweenness":   "#E69F00",
    "label_spread":  "#56B4E9",
    "label_entropy": "#000000",
}
LABEL_FREE_RANKERS = ['degree', 'k_shell', 'peer_ratio', 'nestedness', 'betweenness']
LABEL_AWARE = {'theme_spread': 'label_spread', 'theme_entropy': 'label_entropy'}
RANKER_MARKER = {'degree': 'o', 'k_shell': 's', 'peer_ratio': '^', 'nestedness': 'D',
                 'betweenness': 'v'}
LABEL_AWARE_LS = ':'

BEFORE = "#0072B2"
AFTER  = "#D55E00"
THIRD  = "#009E73"

NEUTRAL = "#7F7F7F"
INK = "#262626"

_SKY, _NAVY = "#56B4E9", "#00263D"
matplotlib.colormaps.register(LinearSegmentedColormap.from_list(
    "thesis_blue", [(0.0, _SKY), (0.424, BEFORE), (1.0, _NAVY)]), force=True)
matplotlib.colormaps.register(LinearSegmentedColormap.from_list(
    "thesis_diverging", [(0.0, "#7A3300"), (0.2, AFTER), (0.5, "#F2F2F2"),
                         (0.875, BEFORE), (1.0, "#003C61")]), force=True)

SEQUENTIAL = "thesis_blue"
DIVERGING  = "thesis_diverging"

FULL = 6.3
HALF = 3.1

BAND_ALPHA = 0.2


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.prop_cycle": cycler(color=OKABE_ITO),
        "image.cmap": SEQUENTIAL,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.grid": True,
        "grid.color": NEUTRAL,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 3,
        "lines.linewidth": 1.4,
        "figure.constrained_layout.use": True,
    })


def sequential(n, lo=0.0, hi=1.0):
    return plt.get_cmap(SEQUENTIAL)(np.linspace(lo, hi, n))


def _contrast_on_white(rgb):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    return 1.05 / (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] + 0.05)


def diverging_lines(n, min_contrast=2.2):
    """n line colours from both ends of the diverging map (blue first, then orange), skipping the pale middle
    whose contrast on white is below min_contrast."""
    cmap = plt.get_cmap(DIVERGING)
    grid = np.linspace(0.0, 1.0, 2001)
    ok = np.array([_contrast_on_white(cmap(p)) >= min_contrast for p in grid])
    orange_in = grid[(grid < 0.5) & ok].max()
    blue_in = grid[(grid > 0.5) & ok].min()
    n_blue = (n + 1) // 2
    pos = np.concatenate([np.linspace(1.0, blue_in, n_blue),
                          np.linspace(orange_in, 0.0, n - n_blue)])
    return cmap(pos)


def text_on(rgb):
    """Choose white or ink text, whichever contrasts more with background colour rgb."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return 'white' if 1.05 / (lum + 0.05) > (lum + 0.05) / 0.07 else INK


def band(ax, x, lo, hi, color, **kw):
    opts = dict(color=color, alpha=BAND_ALPHA, linewidth=0, zorder=1)
    opts.update(kw)
    return ax.fill_between(x, lo, hi, **opts)


def reference_line(ax, value, axis='h', **kw):
    opts = dict(color=NEUTRAL, lw=0.8, ls='--', zorder=1)
    opts.update(kw)
    return ax.axhline(value, **opts) if axis == 'h' else ax.axvline(value, **opts)


def save(fig, name):
    FINAL.mkdir(parents=True, exist_ok=True)
    pdf = FINAL / f'{name}.pdf'
    fig.savefig(pdf, format='pdf')
    fig.savefig(FINAL / f'{name}.png', dpi=200)
    print(f'saved {pdf} (+ .png)')
    return pdf
