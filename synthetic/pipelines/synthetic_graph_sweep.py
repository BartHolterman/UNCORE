import sys
import time
import json
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd

SCRIPT_DIR       = Path(__file__).resolve().parent
PROJECT_ROOT     = SCRIPT_DIR.parent.parent
BASE_OUTPUT_DIR  = SCRIPT_DIR.parent / 'output' / 'synthetic_graph_sweep'

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'data_collection'))
from generate_synthetic_lfr import generate_one
from core_removal_eval import (
    run_core_removal_eval, edges_to_incidence, ALL_RANKERS, DETECTORS)

DETECTOR = DETECTORS['plain']


def _init_worker(method):
    global DETECTOR
    DETECTOR = DETECTORS[method]


def output_dir(method):
    if method == 'plain':
        return BASE_OUTPUT_DIR
    return BASE_OUTPUT_DIR.with_name(f'{BASE_OUTPUT_DIR.name}_{method}')

N_U       = 2000
N_V       = 3000
TAU_DEG_U = 2.5
TAU_DEG_V = 2.5
TAU_COMM  = 1.5
AVG_DEG_U = 8
MIN_DEG_U = 2
MAX_DEG_U = 25
MIN_COMM  = 100
MAX_COMM  = 400
BASE_SEED = 42

CORE_MAX            = 500
MU_VALUES           = [round(float(x), 3) for x in np.linspace(0.0, 1.0, 8)]
CORE_SIZES          = [int(round(x)) for x in np.linspace(0, CORE_MAX, 8)]
ATTACH_FRACS        = [round(float(x), 3) for x in np.linspace(0.0, 1.0, 8)]
N_TRIALS            = 2
REMOVAL_PERCENTAGES = [0, 1, 2, 5, 10, 20, 30, 50]
DEFAULT_WORKERS     = 4


def sweep_config(method):
    return {
        'method': method,
        'lfr': {
            'N_U': N_U, 'N_V': N_V,
            'tau_deg_U': TAU_DEG_U, 'tau_deg_V': TAU_DEG_V, 'tau_comm': TAU_COMM,
            'avg_deg_U': AVG_DEG_U, 'min_deg_U': MIN_DEG_U, 'max_deg_U': MAX_DEG_U,
            'min_comm': MIN_COMM, 'max_comm': MAX_COMM,
            'base_seed': BASE_SEED,
        },
        'grid': {
            'mu': MU_VALUES, 'core_sizes': CORE_SIZES, 'attach_fracs': ATTACH_FRACS,
            'n_trials': N_TRIALS, 'removal_pcts': REMOVAL_PERCENTAGES,
        },
    }


def cell_seed(mu, n_core_v, attach, trial):
    return (BASE_SEED + 7000 * trial + int(round(mu * 1000))
            + 13 * n_core_v + int(round(attach * 100)))


def generate_and_eval(mu, n_core_v, attach, trial):
    """Generate one LFR graph with planted core and run the removal eval.
    Returns (K, seed, n_edges, recovery_rows, coreid_rows)."""
    seed = cell_seed(mu, n_core_v, attach, trial)
    edges, u_labels, _v_labels, K, is_core_v = generate_one(
        N_U, N_V, TAU_DEG_U, TAU_DEG_V, TAU_COMM, mu,
        AVG_DEG_U, MIN_DEG_U, MAX_DEG_U,
        MIN_COMM, MAX_COMM, seed,
        n_core_v=n_core_v, core_attach_frac=attach,
    )
    incidence = edges_to_incidence(edges)
    rec, cid = run_core_removal_eval(
        incidence, u_labels, is_core_v,
        removal_pcts=REMOVAL_PERCENTAGES, rankers=ALL_RANKERS, detector=DETECTOR)
    return K, seed, len(edges), rec, cid


def worker(task):
    t0 = time.time()
    if task[0] == 'nocore':
        _, mu, trial = task
        K, seed, n_edges, rec, cid = generate_and_eval(mu, 0, 0.0, trial)
    else:
        _, mu, core, attach, trial = task
        K, seed, n_edges, rec, cid = generate_and_eval(mu, core, attach, trial)
    return task, K, seed, n_edges, rec, cid, time.time() - t0


def build_tasks():
    """One 'nocore' task per (mu, trial) plus a 'cored' task per core > 0 and attach > 0 cell."""
    tasks = []
    for mu in MU_VALUES:
        for trial in range(N_TRIALS):
            tasks.append(('nocore', mu, trial))
            for core in CORE_SIZES[1:]:
                for attach in ATTACH_FRACS[1:]:
                    tasks.append(('cored', mu, core, attach, trial))
    return tasks


def expand_to_grid(results):
    """Spread results over the full grid; cells with core == 0 or attach == 0 reuse the no-core result."""
    rec_all, cid_all = [], []
    for mu in MU_VALUES:
        for trial in range(N_TRIALS):
            for core in CORE_SIZES:
                for attach in ATTACH_FRACS:
                    if core == 0 or attach == 0:
                        K, seed, _ne, rec, cid, _t = results[('nocore', mu, trial)]
                    else:
                        K, seed, _ne, rec, cid, _t = results[('cored', mu, core, attach, trial)]
                    stamp = {'mu': mu, 'n_core_v': core, 'core_attach_frac': attach,
                             'trial': trial, 'seed': seed, 'K_true': K}
                    rec_all.extend({**r, **stamp} for r in rec)
                    cid_all.extend({**r, **stamp} for r in cid)
    return pd.DataFrame(rec_all), pd.DataFrame(cid_all)


def run_sweep(workers, method):
    tasks = build_tasks()
    print(f"Grid: {len(MU_VALUES)} mu x {len(CORE_SIZES)} core x "
          f"{len(ATTACH_FRACS)} attach x {N_TRIALS} trials")
    print(f"Distinct graphs to evaluate: {len(tasks)} (no-core cells deduped); "
          f"workers={workers}; detector={method}")
    results = {}
    t0 = time.time()
    with Pool(processes=workers, initializer=_init_worker, initargs=(method,)) as pool:
        for i, out in enumerate(pool.imap_unordered(worker, tasks)):
            task, K, seed, n_edges, rec, cid, dt = out
            results[task] = (K, seed, n_edges, rec, cid, dt)
            elapsed = time.time() - t0
            rate = elapsed / (i + 1)
            eta = rate * (len(tasks) - i - 1)
            print(f"  [{i+1:>3d}/{len(tasks)}] {task[0]:>6s} mu={task[1]} "
                  f"edges={n_edges:>7d} cellt={dt:5.1f}s  "
                  f"elapsed={elapsed/60:5.1f}m eta={eta/60:5.1f}m", flush=True)
    print(f"\nEvaluated {len(tasks)} graphs in {(time.time()-t0)/60:.1f} min")
    return expand_to_grid(results)


def aggregate(rec_df, cid_df):
    rkeys = ['mu', 'n_core_v', 'core_attach_frac', 'ranker', 'pct_removed']
    rec_agg = (rec_df.groupby(rkeys)
               .agg(NMI_U_mean=('NMI_U', 'mean'), NMI_U_std=('NMI_U', 'std'),
                    ARI_U_mean=('ARI_U', 'mean'), ARI_U_std=('ARI_U', 'std'),
                    n_communities_mean=('n_communities', 'mean'),
                    frac_total_bridges_removed_mean=('frac_total_bridges_removed', 'mean'),
                    frac_removed_is_bridge_mean=('frac_removed_is_bridge', 'mean'),
                    n_trials=('NMI_U', 'size'))
               .reset_index())

    ckeys = ['mu', 'n_core_v', 'core_attach_frac', 'ranker']
    cid_agg = (cid_df.groupby(ckeys)
               .agg(precision_at_k_mean=('precision_at_k', 'mean'),
                    precision_at_k_std=('precision_at_k', 'std'),
                    recall_at_k_mean=('recall_at_k', 'mean'),
                    recall_at_k_std=('recall_at_k', 'std'),
                    auc_mean=('auc', 'mean'), auc_std=('auc', 'std'),
                    true_core_size_mean=('true_core_size', 'mean'),
                    n_trials=('auc', 'size'))
               .reset_index())

    for df in (rec_agg, cid_agg):
        std_cols = [c for c in df.columns if c.endswith('_std')]
        df[std_cols] = df[std_cols].fillna(0.0)
    return rec_agg, cid_agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true',
                    help='tiny grid for a fast end-to-end check')
    ap.add_argument('--force', action='store_true',
                    help='recompute even if raw CSVs already exist')
    ap.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                    help='parallel worker processes')
    ap.add_argument('--method', choices=sorted(DETECTORS), default='plain',
                    help="community detector: 'plain' bipartite-unaware Louvain "
                         "(legacy) or 'barber' Barber-modularity LP-BRIM. Non-plain "
                         "methods write to a method-tagged output dir.")
    ap.add_argument('--probe', nargs=3, type=float, metavar=('MU', 'CORE', 'ATTACH'),
                    help='time a single cell and exit (no CSV written)')
    args = ap.parse_args()

    global MU_VALUES, CORE_SIZES, ATTACH_FRACS, N_TRIALS, REMOVAL_PERCENTAGES, DETECTOR
    DETECTOR = DETECTORS[args.method]

    if args.probe:
        mu, core, attach = args.probe[0], int(args.probe[1]), args.probe[2]
        print(f"[probe] mu={mu} core={core} attach={attach} "
              f"(removal pts={REMOVAL_PERCENTAGES})")
        t0 = time.time()
        K, seed, n_edges, rec, cid = generate_and_eval(mu, core, attach, 0)
        print(f"[probe] edges={n_edges}  cell time={time.time()-t0:.1f}s  "
              f"K={K}  rec_rows={len(rec)}  cid_rows={len(cid)}")
        return

    if args.smoke:
        MU_VALUES = [0.0, 0.3]
        CORE_SIZES = [0, 200]
        ATTACH_FRACS = [0.0, 0.7]
        N_TRIALS = 1
        REMOVAL_PERCENTAGES = [0, 5, 10, 20]

    out_dir = output_dir(args.method)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_csv = out_dir / 'recovery.csv'
    cid_csv = out_dir / 'core_id.csv'

    print("=" * 70)
    print("Synthetic graph-structure sweep (mu x core size x core strength)")
    print(f"  method = {args.method}  ->  {out_dir}/")
    print(f"  mu     = {MU_VALUES}")
    print(f"  core   = {CORE_SIZES}")
    print(f"  attach = {ATTACH_FRACS}")
    print("=" * 70)

    if rec_csv.exists() and cid_csv.exists() and not args.force:
        print("[reuse] loading raw CSVs (use --force to recompute)")
        rec_df = pd.read_csv(rec_csv)
        cid_df = pd.read_csv(cid_csv)
    else:
        rec_df, cid_df = run_sweep(args.workers, args.method)
        rec_df.to_csv(rec_csv, index=False)
        cid_df.to_csv(cid_csv, index=False)

    rec_agg, cid_agg = aggregate(rec_df, cid_df)
    rec_agg.to_csv(out_dir / 'recovery_agg.csv', index=False)
    cid_agg.to_csv(out_dir / 'core_id_agg.csv', index=False)

    with open(out_dir / 'sweep_config.json', 'w') as f:
        json.dump(sweep_config(args.method), f, indent=2)

    print(f"\nSaved to {out_dir}/")
    for f in ['recovery.csv', 'core_id.csv', 'recovery_agg.csv',
              'core_id_agg.csv', 'sweep_config.json']:
        print(f"  - {f}")


if __name__ == '__main__':
    main()
