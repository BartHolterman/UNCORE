import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from synthetic.generators.affiliation_core import (
    generate, measure_axes, removal_benefit)

OUT = ROOT / 'synthetic/output/phase_diagram/participation_steepness_om40.csv'
P_VALS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.85, 0.93, 1.0]
SETTINGS = [
    ('vheavy_om40', dict(pi_core=0.85, overlap=0.40)),
]
BASE = dict(n_specific_per_comm=60, bundle_size=30, broadness=0.15)
REPS, SEEDS, PCTS = 5, (42, 43), (1, 3, 4, 4.5, 5, 8)


def main():
    global OUT, SETTINGS
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=SETTINGS[0][0], help='value of the setting column')
    ap.add_argument('--pi-core', type=float, default=SETTINGS[0][1]['pi_core'])
    ap.add_argument('--overlap', type=float, default=SETTINGS[0][1]['overlap'])
    ap.add_argument('--out', default=OUT.name, help='file name inside synthetic/output/phase_diagram/')
    args = ap.parse_args()
    SETTINGS = [(args.name, dict(pi_core=args.pi_core, overlap=args.overlap))]
    OUT = OUT.parent / args.out
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for name, kw in SETTINGS:
        for pb in P_VALS:
            acc = []
            for rep in range(REPS):
                g = generate(seed=rep, p_bridge=pb, **BASE, **kw)
                ax = measure_axes(g)
                rb = removal_benefit(g, pcts=PCTS, seeds=SEEDS, fixed_pct=5)
                acc.append((ax['participation_norm'], rb['baseline_ari'],
                            {p: rb['per_pct'][p][0] for p in PCTS}))
            row = {'setting': name, 'p_bridge': pb, **kw,
                   'participation': float(np.mean([a[0] for a in acc])),
                   'baseline_ari': float(np.mean([a[1] for a in acc])),
                   'baseline_ari_std': float(np.std([a[1] for a in acc], ddof=1))}
            for p in PCTS:
                vals = [a[2][p] for a in acc]
                row[f'ari_{p}'] = float(np.mean(vals))
                row[f'ari_{p}_std'] = float(np.std(vals, ddof=1))
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT, index=False)
        sub = [r for r in rows if r['setting'] == name]
        print(f"{name:14s} baseline: " +
              " ".join(f"{r['baseline_ari']:.2f}" for r in sub) +
              f"   ({time.time()-t0:.0f}s)", flush=True)
    print(f"saved {OUT}")
    print("STEEPNESS-DONE", flush=True)


if __name__ == '__main__':
    main()
