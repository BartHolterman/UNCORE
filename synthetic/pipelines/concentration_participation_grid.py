import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from synthetic.generators.affiliation_core import (
    generate, measure_axes, removal_benefit)

OUT = ROOT / 'synthetic/output/phase_diagram/concentration_participation_hi.csv'
PI_VALS = [0.30, 0.45, 0.60, 0.70, 0.78, 0.85, 0.90]
P_VALS = [0.0, 0.25, 0.5, 0.75, 1.0]
BASE = dict(n_specific_per_comm=60, bundle_size=30, overlap=0.25,
            broadness=0.15)
REPS, SEEDS = 5, (42, 43)


def main():
    rows, t0 = [], time.time()
    for pi in PI_VALS:
        for pb in P_VALS:
            conc, part, base, after = [], [], [], []
            for rep in range(REPS):
                g = generate(seed=rep, pi_core=pi, p_bridge=pb, **BASE)
                ax = measure_axes(g)
                rb = removal_benefit(g, pcts=(5,), seeds=SEEDS, fixed_pct=5)
                conc.append(ax['concentration'])
                part.append(ax['participation_norm'])
                base.append(rb['baseline_ari'])
                after.append(rb['per_pct'][5][0])
            ben = np.array(after) - np.array(base)
            rows.append({'pi_core': pi, 'p_bridge': pb,
                         'concentration': float(np.mean(conc)),
                         'participation': float(np.mean(part)),
                         'baseline_ari': float(np.mean(base)),
                         'ari_5': float(np.mean(after)),
                         'benefit': float(ben.mean()),
                         'benefit_std': float(ben.std(ddof=1))})
            pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"pi_core={pi} done ({time.time()-t0:.0f}s)", flush=True)
    print(f"saved {OUT}")
    print("CONC-PART-DONE", flush=True)


if __name__ == '__main__':
    main()
