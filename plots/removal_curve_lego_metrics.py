import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
CSV = (ROOT / 'core_removal/output/lego_core_removal_filtered_lwcc_barber_lv'
       / 'results_degree_perseed.csv')
OUT = SCRIPT_DIR / 'output' / 'removal_curve_lego_metrics'

C_ARI, C_NMI, C_COMM, C_ISO = '#3568ab', '#b1543a', '#118a67', '#83549b'
XLABEL = 'parts removed (% of item side)'
TITLE = 'LEGO, parts removed by degree'
COUNT_FMT = FuncFormatter(lambda v, _: f'{v:,.0f}')


def load():
    d = pd.read_csv(CSV)
    g = d.groupby('pct_removed')
    agg = pd.DataFrame({
        'ARI': g.ARI_U.mean(), 'ARI_sd': g.ARI_U.std(ddof=1),
        'NMI': g.NMI_U.mean(), 'NMI_sd': g.NMI_U.std(ddof=1),
        'n_comm': g.n_communities.mean(), 'n_comm_sd': g.n_communities.std(ddof=1),
        'n_single': g.n_singleton_communities.mean(),
        'n_sets_isolated': g.n_sets_isolated.first(),
        'n_sets': g.n_sets.first(),
        'n_seeds': g.seed.nunique(),
    }).sort_index()
    return agg


def band(ax, x, m, s, color):
    poly = ax.fill_between(x, m - s, m + s, color=color, alpha=0.13, lw=0)
    poly.set_rasterized(True)


def line(ax, x, y, color, marker, label, ms=4.5):
    return ax.plot(x, y, color=color, lw=1.8, marker=marker, ms=ms,
                   mec='white', mew=0.5, label=label)[0]


def style(ax):
    ax.grid(color='0.88', lw=0.6)
    ax.spines[['top', 'right']].set_visible(False)


def xaxis(ax):
    ax.set_xlabel(XLABEL)
    ax.set_xlim(-1, 96)
    ax.set_xticks(range(0, 100, 10))
    ax.set_xticks(range(0, 96, 5), minor=True)


def scores(ax, x, agg):
    band(ax, x, agg.ARI, agg.ARI_sd, C_ARI)
    h1 = line(ax, x, agg.ARI, C_ARI, 'o', 'ARI')
    band(ax, x, agg.NMI, agg.NMI_sd, C_NMI)
    h2 = line(ax, x, agg.NMI, C_NMI, 's', 'NMI')
    return [h1, h2]


def counts(ax, x, agg, scale=1.0, suffix=''):
    band(ax, x, agg.n_comm / scale, agg.n_comm_sd / scale, C_COMM)
    h1 = line(ax, x, agg.n_comm / scale, C_COMM, '^', 'detected communities' + suffix)
    h2 = line(ax, x, agg.n_sets_isolated / scale, C_ISO, 'D',
              'sets without edges' + suffix, ms=4)
    return [h1, h2]


def fig_single(agg):
    x = agg.index.values
    n_sets = int(agg.n_sets.iloc[0])
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    handles = scores(ax, x, agg)
    handles += counts(ax, x, agg, scale=n_sets, suffix=' / number of sets')
    ax.set_ylabel('score (ARI, NMI)  or  fraction of sets (counts)')
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(handles=handles, fontsize=9, frameon=False, loc='lower right',
              bbox_to_anchor=(1.0, 0.06), handlelength=2.2)
    ax.set_title(TITLE, fontsize=12)
    xaxis(ax); style(ax)
    return fig, 'removal_curve_lego_metrics_single'


def fig_twin(agg):
    x = agg.index.values
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    handles = scores(ax, x, agg)
    ax.set_ylabel('score (ARI, NMI)')
    ax.set_ylim(0, 0.7)
    ax2 = ax.twinx()
    handles += counts(ax2, x, agg)
    ax2.set_ylabel('count')
    ax2.set_ylim(0, 14_500)
    ax2.yaxis.set_major_formatter(COUNT_FMT)
    ax2.grid(False)
    ax2.spines[['top', 'left']].set_visible(False)
    ax.legend(handles=handles, fontsize=9, frameon=False, loc='lower right',
              bbox_to_anchor=(1.0, 0.06), handlelength=2.2)
    ax.set_title(TITLE, fontsize=12)
    xaxis(ax); style(ax)
    return fig, 'removal_curve_lego_metrics_twin'


def fig_stacked(agg):
    x = agg.index.values
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 7.2), sharex=True,
                                   gridspec_kw={'hspace': 0.08})
    scores(ax1, x, agg)
    ax1.set_ylabel('score')
    ax1.set_ylim(0, 0.7)
    ax1.legend(fontsize=9, frameon=False, loc='center right', handlelength=2.2)
    ax1.set_title(TITLE, fontsize=12)
    counts(ax2, x, agg)
    ax2.set_ylabel('count')
    ax2.set_ylim(0, None)
    ax2.yaxis.set_major_formatter(COUNT_FMT)
    ax2.legend(fontsize=9, frameon=False, loc='upper left', handlelength=2.2)
    xaxis(ax2)
    for ax in (ax1, ax2):
        style(ax)
    return fig, 'removal_curve_lego_metrics_stacked'


def fig_side(agg):
    x = agg.index.values
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4),
                                   gridspec_kw={'wspace': 0.22})
    scores(ax1, x, agg)
    ax1.set_ylabel('score')
    ax1.set_ylim(0, 0.7)
    ax1.legend(fontsize=9, frameon=False, loc='upper right', handlelength=2.2)
    counts(ax2, x, agg)
    ax2.set_ylabel('count')
    ax2.set_ylim(0, 14_500)
    ax2.yaxis.set_major_formatter(COUNT_FMT)
    ax2.legend(fontsize=9, frameon=False, loc='upper left', handlelength=2.2)
    for ax in (ax1, ax2):
        xaxis(ax); style(ax)
    fig.suptitle(TITLE, fontsize=12, y=0.98)
    return fig, 'removal_curve_lego_metrics'


LAYOUTS = {'side': fig_side, 'stacked': fig_stacked, 'single': fig_single,
           'twin': fig_twin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', choices=sorted(LAYOUTS) + ['all'], default='side')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    agg = load()
    agg.to_csv(OUT / 'removal_curve_lego_metrics.csv')
    print(agg.round(3).to_string())
    names = sorted(LAYOUTS) if args.layout == 'all' else [args.layout]
    for name in names:
        fig, stem = LAYOUTS[name](agg)
        fig.savefig(OUT / f'{stem}.png', dpi=200, bbox_inches='tight')
        fig.savefig(OUT / f'{stem}.pdf', bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f'saved {OUT / stem}.{{png,pdf}}')


if __name__ == '__main__':
    main()
