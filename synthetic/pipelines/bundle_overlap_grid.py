import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from synthetic.generators.affiliation_core import (
    generate, measure_axes, removal_benefit)

OUT = ROOT / 'synthetic/output/phase_diagram/bundle_overlap.csv'
B_VALS = [6, 10, 16, 25, 35, 45]
OM_VALS = [0.10, 0.20, 0.30, 0.45, 0.60, 0.75]
BASE = dict(n_specific_per_comm=60, pi_core=0.75, p_bridge=1.0, broadness=0.15)
REPS, SEEDS = 5, (42, 43)


def main():
    rows, t0 = [], time.time()
    for om in OM_VALS:
        for bs in B_VALS:
            conc, part, bund, base, after = [], [], [], [], []
            for rep in range(REPS):
                g = generate(seed=rep, bundle_size=bs, overlap=om, **BASE)
                ax = measure_axes(g)
                rb = removal_benefit(g, pcts=(5,), seeds=SEEDS, fixed_pct=5)
                conc.append(ax['concentration'])
                part.append(ax['participation_norm'])
                bund.append(ax['bundle_median'])
                base.append(rb['baseline_ari'])
                after.append(rb['per_pct'][5][0])
            ben = np.array(after) - np.array(base)
            rows.append({'bundle_size': bs, 'overlap': om,
                         'concentration': float(np.mean(conc)),
                         'participation': float(np.mean(part)),
                         'bundle_median': float(np.mean(bund)),
                         'baseline_ari': float(np.mean(base)),
                         'ari_5': float(np.mean(after)),
                         'benefit': float(ben.mean()),
                         'benefit_std': float(ben.std(ddof=1))})
            pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"overlap={om} done ({time.time()-t0:.0f}s)", flush=True)
    print(f"saved {OUT}")
    print("BUNDLE-OVERLAP-DONE", flush=True)


if __name__ == '__main__':
    main()
