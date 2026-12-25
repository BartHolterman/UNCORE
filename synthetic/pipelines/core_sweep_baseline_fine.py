import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'data_collection'))

from generate_synthetic_lfr import generate_one
from synthetic.pipelines.core_removal_eval import edges_to_incidence
from synthetic.pipelines.synthetic_graph_sweep import (
    N_U, N_V, TAU_DEG_U, TAU_DEG_V, TAU_COMM, AVG_DEG_U, MIN_DEG_U, MAX_DEG_U,
    MIN_COMM, MAX_COMM, BASE_SEED, CORE_SIZES, ATTACH_FRACS)
from core_removal.pipelines.core_removal_nmi import build_graph, evaluate_cell, DETECTORS

OUT = ROOT / 'synthetic' / 'output' / 'core_sweep_baseline_fine'
MU_VALUES = [0.0, 0.1, 0.2, 0.3]
N_TRIALS = 5
DET_SEED = 42


def one_cell(args):
    """Baseline ARI (no removal) mean/std over N_TRIALS LFR graphs for one (mu, core, attach) cell."""
    mu, core, attach = args
    aris = []
    for trial in range(N_TRIALS):
        seed = BASE_SEED + hash((round(mu, 3), core, round(attach, 3), trial)) % 10**6
        edges, u_labels, _v, _k, _core = generate_one(
            N_U, N_V, TAU_DEG_U, TAU_DEG_V, TAU_COMM, mu,
            AVG_DEG_U, MIN_DEG_U, MAX_DEG_U, MIN_COMM, MAX_COMM, seed,
            n_core_v=core, core_attach_frac=attach)
        inc = edges_to_incidence(edges)
        set_list = list(range(N_U))
        part_list = sorted({v for ps in inc.values() for v in ps})
        G = build_graph(set_list, part_list, inc)
        _, _, ari, _ = evaluate_cell(
            G, set_list, np.asarray(u_labels),
            lambda g: DETECTORS['barber_lv'](g, seed=DET_SEED))
        aris.append(ari)
    return dict(mu=mu, n_core_v=core, core_attach_frac=attach,
                ARI_mean=float(np.mean(aris)), ARI_std=float(np.std(aris, ddof=1)),
                n_trials=N_TRIALS)


def main():
    global MU_VALUES
    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / 'baseline.csv'
    if len(sys.argv) > 1:
        MU_VALUES = [float(x) for x in sys.argv[1:]]
        out_csv = OUT / ('baseline_mu_' + '_'.join(sys.argv[1:]) + '.csv')
    tasks, degen = [], []
    for mu in MU_VALUES:
        tasks.append((mu, 0, 0.0))
        for core in CORE_SIZES[1:]:
            for attach in ATTACH_FRACS[1:]:
                tasks.append((mu, core, attach))
            degen.append((mu, core, 0.0))
        for attach in ATTACH_FRACS[1:]:
            degen.append((mu, 0, attach))

    t0 = time.time()
    with Pool(8) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(one_cell, tasks), 1):
            rows.append(r)
            print(f"[{i}/{len(tasks)}] mu={r['mu']} core={r['n_core_v']} "
                  f"attach={r['core_attach_frac']} ARI={r['ARI_mean']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    base = {r['mu']: r for r in rows if r['n_core_v'] == 0}
    extra = [dict(base[mu], n_core_v=c, core_attach_frac=a) for mu, c, a in degen]
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    df.to_csv(out_csv, index=False)
    print(f"saved {out_csv} ({len(df)} rows, {time.time()-t0:.0f}s)")
    print("SWEEP-DONE")


if __name__ == '__main__':
    main()
