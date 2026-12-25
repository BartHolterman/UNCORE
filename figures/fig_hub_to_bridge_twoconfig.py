import pandas as pd
import matplotlib.pyplot as plt

import style

PD = style.ROOT / 'synthetic/output/phase_diagram'


def main():
    style.apply()
    hi = pd.read_csv(PD / 'participation_steepness_om40.csv').sort_values('p_bridge')
    lo = pd.read_csv(PD / 'participation_steepness8.csv').sort_values('p_bridge')

    fig, ax = plt.subplots(figsize=(style.FULL, 3.2))
    style.band(ax, hi.p_bridge, hi.baseline_ari - hi.baseline_ari_std,
               hi.baseline_ari + hi.baseline_ari_std, style.BEFORE)
    style.band(ax, lo.p_bridge, lo.ari_5 - lo.ari_5_std, lo.ari_5 + lo.ari_5_std,
               style.AFTER)
    ax.plot(hi.p_bridge, hi.baseline_ari, color=style.BEFORE, lw=1.4, marker='o', ms=3.5,
            mec='white', mew=0.4, label='before core removal', zorder=3)
    ax.plot(lo.p_bridge, lo.ari_5, color=style.AFTER, lw=1.4, marker='s', ms=3.5,
            mec='white', mew=0.4, label='after core removal', zorder=3)
    ax.set_xlabel('attachment parameter $b$')
    ax.set_ylabel('ARI')
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(-0.02, 1.02)
    ax.legend(loc='upper right')
    style.save(fig, 'fig_hub_to_bridge_twoconfig')


if __name__ == '__main__':
    main()
