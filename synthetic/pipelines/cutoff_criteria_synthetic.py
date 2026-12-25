import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from synthetic.generators.affiliation_core import generate, measure_axes
from core_removal.pipelines.core_removal_nmi import (
    build_graph, evaluate_cell, lcc_frac, DETECTORS)
from core_removal.pipelines.null_baseline import rewire_bipartite
from core_removal.pipelines.rewiring_lib import degrees
from community_detection.methods.bipartide_cd.barber import barber_modularity

OUT_DIR = ROOT / 'synthetic/output/cutoff'
OUT = OUT_DIR / 'synthetic_curves.csv'

N_SPEC = 60
CORE_FRACS = [0.01, 0.02, 0.05, 0.10, 0.15]
BUNDLES = [10, 20, 30, 45]
OVERLAPS = [0.20, 0.35]
PCTS = (0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25)
REPS, SEEDS = 3, (42, 43)
CONFIG_REPS = 5
FIXED = dict(n_specific_per_comm=N_SPEC, pi_core=0.75, p_bridge=1.0,
             broadness=0.15)


def core_count(frac, m_spec):
    """Core size such that core items make up `frac` of all items."""
    return max(1, int(round(frac * m_spec / (1.0 - frac))))


def residual_incidence(inc, keepset):
    return {s: {p for p in ps if p in keepset} for s, ps in inc.items()}


def sweep_one(cfg):
    """For one generated graph, record ARI and Barber modularity vs. a rewired null (abs_Q) at each
    top-degree removal percentage; returns (rows, runtime)."""
    cf, bs, om, rep = cfg
    t0 = time.time()
    m_spec = 8 * N_SPEC
    cs = core_count(cf, m_spec)
    g = generate(seed=rep, core_size=cs, bundle_size=bs, overlap=om, **FIXED)
    inc, set_list, part_list = g['incidence'], g['set_list'], g['part_list']
    labels = np.asarray(g['labels'])
    ax = measure_axes(g)
    det = DETECTORS['barber_lv']
    _, deg_part = degrees(inc)
    ranked = sorted(deg_part, key=lambda p: deg_part[p], reverse=True)
    M = len(part_list)
    is_core = g['is_core']
    n_core_total = sum(is_core.values())

    rows = []

    def cell(keep, pct):
        keepset = set(keep)
        G = build_graph(set_list, keep, inc)
        aris, ncs, qbs = [], [], []
        for s in SEEDS:
            mp, _, ari, nc = evaluate_cell(G, set_list, labels,
                                           (lambda gg, ss=s: det(gg, seed=ss)))
            aris.append(ari); ncs.append(nc); qbs.append(barber_modularity(G, mp))
        res_inc = residual_incidence(inc, keepset)
        qcs = []
        for c in range(CONFIG_REPS):
            inc_r, _, _ = rewire_bipartite(res_inc, np.random.default_rng(7000 + int(pct * 10) + c))
            Gr = build_graph(set_list, keep, inc_r)
            qcs.append(barber_modularity(Gr, det(Gr, seed=1000 + c)))
        removed = [p for p in part_list if p not in keepset]
        rows.append({
            'core_frac_planted': cf, 'core_size': cs, 'bundle_size': bs,
            'overlap': om, 'rep': rep, 'p_bridge': FIXED['p_bridge'],
            'concentration': ax['concentration'], 'participation': ax['participation_norm'],
            'bundle_median': ax['bundle_median'],
            'pct_removed': float(pct), 'n_removed': len(removed), 'n_items': M,
            'core_removed_frac': (sum(is_core[p] for p in removed) / n_core_total
                                  if n_core_total else float('nan')),
            'noncore_removed': sum(1 for p in removed if not is_core[p]),
            'ARI': float(np.mean(aris)), 'n_comm': float(np.mean(ncs)),
            'lcc_frac': float(lcc_frac(G)),
            'Q_B': float(np.mean(qbs)), 'Q_config': float(np.mean(qcs)),
            'abs_Q': float(np.mean(qbs) - np.mean(qcs)),
            'n_seeds': len(SEEDS), 'n_config': CONFIG_REPS})

    cell(list(part_list), 0.0)
    for pct in PCTS:
        k = int(round(pct / 100.0 * M))
        if k == 0 or k >= M:
            continue
        drop = set(ranked[:k])
        cell([p for p in part_list if p not in drop], pct)
    return rows, time.time() - t0


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--p-bridge', type=float, default=FIXED['p_bridge'],
                    help='1 = bridge core (default), 0 = hub core')
    ap.add_argument('--reps', type=int, default=REPS)
    ap.add_argument('--out', default=OUT.name,
                    help='file name inside synthetic/output/cutoff/')
    args = ap.parse_args()
    FIXED['p_bridge'] = args.p_bridge
    OUT = OUT_DIR / args.out
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cfgs = [(cf, bs, om, rep) for cf in CORE_FRACS for bs in BUNDLES
            for om in OVERLAPS for rep in range(args.reps)]
    print(f'{len(cfgs)} config x rep sweeps, {len(PCTS)+1} cells each, '
          f'p_bridge={FIXED["p_bridge"]}, workers={args.workers} -> {OUT.name}',
          flush=True)
    out, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for i, (rows, dt) in enumerate(pool.imap_unordered(sweep_one, cfgs)):
            out.extend(rows)
            pd.DataFrame(out).to_csv(OUT, index=False)
            r = rows[0]
            el = time.time() - t0
            print(f'  [{i+1:>3d}/{len(cfgs)}] core={r["core_frac_planted"]} '
                  f'bundle={r["bundle_size"]} om={r["overlap"]} rep={r["rep"]} '
                  f'({dt:.0f}s; elapsed {el/60:.1f}m, '
                  f'eta {el/(i+1)*(len(cfgs)-i-1)/60:.1f}m)', flush=True)
    print(f'saved {OUT}')
    print('SYNTH-CUTOFF-DONE', flush=True)


if __name__ == '__main__':
    main()
