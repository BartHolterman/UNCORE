import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.characterize_core import load, DATASETS
from core_removal.pipelines.core_removal_nmi import build_graph, evaluate_cell, DETECTORS
from core_removal.pipelines.rewiring_lib import degrees, core_participation

OUT = ROOT / 'plots' / 'output' / 'participation_labelfree'
HELPS = {'lego', 'mtg', 'newsgroups'}
TOP_FRAC = 0.01
SEED = 42


def one(dataset):
    """Normalised core participation using true labels vs detected Barber-LV communities, plus baseline ARI."""
    data, _ = load(dataset, exclude_nonbuilding=(dataset == 'lego'))
    inc, set_list, part_list = data['incidence'], data['set_list'], data['part_list']
    labels = np.asarray(data['set_theme_labels'])
    _, dp = degrees(inc)
    nL = len(set(int(l) for l in labels if l >= 0))
    p_label = core_participation(inc, set_list, labels, TOP_FRAC, dp)[0] / (1 - 1.0 / max(2, nL))
    m0, _, ari0, _ = evaluate_cell(build_graph(set_list, part_list, inc), set_list,
                                   labels, lambda g: DETECTORS['barber_lv'](g, seed=SEED))
    detected = np.array([m0.get(('u', i), -1) for i in range(len(set_list))])
    nD = len(set(int(c) for c in detected if c >= 0))
    p_free = core_participation(inc, set_list, detected, TOP_FRAC, dp)[0] / (1 - 1.0 / max(2, nD))
    row = {'dataset': dataset, 'participation_label': p_label,
           'participation_labelfree': p_free, 'baseline_ari': ari0,
           'n_detected_comm': nD, 'helps': dataset in HELPS}
    print(f"  {dataset:13s} label={p_label:.3f}  label-FREE={p_free:.3f}  "
          f"baseARI={ari0:.3f}  #det.comm={nD}", flush=True)
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in DATASETS:
        try:
            rows.append(one(ds))
        except Exception as e:
            print(f"  !! {ds}: {type(e).__name__}: {e}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'results.csv', index=False)

    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 12})
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.plot([0, 1], [0, 1], color='#bbb', ls=':', lw=1, zorder=0)
    ax.axhline(0.5, color='#999', ls='--', lw=0.8)
    for _, r in df.iterrows():
        color = '#16a085' if r['helps'] else '#c0392b'
        ax.scatter(r['participation_label'], r['participation_labelfree'], s=150,
                   color=color, edgecolors='k', linewidths=0.7, zorder=3)
        ax.annotate(r['dataset'], (r['participation_label'], r['participation_labelfree']),
                    textcoords='offset points', xytext=(8, 5), fontsize=10.5)
    ax.set_xlabel('core participation, label-aware (true communities)')
    ax.set_ylabel('core participation, LABEL-FREE (detected communities)')
    r = df['participation_label'].corr(df['participation_labelfree'])
    ax.set_title(f'Participation survives going label-free (Pearson r = {r:.2f})\n'
                 'bridges stay high (>0.6), hubs stay low (<0.2); compressed but ordered')
    ax.scatter([], [], s=120, color='#16a085', edgecolors='k', label='removal helps')
    ax.scatter([], [], s=120, color='#c0392b', edgecolors='k', label='removal hurts')
    ax.legend(loc='lower right', framealpha=0.95)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / 'label_vs_free.png', dpi=150, bbox_inches='tight')
    print(f"\nsaved {OUT}/label_vs_free.png")
    print(f"Pearson(label, label-free) = {r:.3f}")


if __name__ == '__main__':
    main()
