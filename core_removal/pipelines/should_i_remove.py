import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.rewiring_lib import (
    degrees, edge_concentration, core_participation)
from core_removal.pipelines.core_removal_nmi import (
    build_graph, evaluate_cell, DETECTORS)

CONC_MIN = 0.30
PART_MIN = 0.40
BUNDLE_MIN = 13


def measure_labelfree(incidence, set_list, part_list, seed=42):
    """Label-free gate features: top-5 % edge concentration, normalised participation on detected communities, median set size."""
    _, dp = degrees(incidence)
    concentration = edge_concentration(incidence, 0.05, dp)
    bundle_median = float(np.median([len(incidence[s]) for s in set_list]))

    G = build_graph(set_list, part_list, incidence)
    mapping = DETECTORS['barber_lv'](G, seed=seed)
    detected = np.array([mapping.get(('u', i), -1) for i in range(len(set_list))])
    n_det = len(set(int(c) for c in detected if c >= 0))
    ceil = 1.0 - 1.0 / max(2, n_det)
    part_raw, n_core = core_participation(incidence, set_list, detected, 0.01, dp)
    participation = (part_raw / ceil) if ceil else float('nan')
    return dict(concentration=float(concentration),
                participation_labelfree=float(participation),
                bundle_median=bundle_median, n_detected_comm=n_det,
                n_core_parts=int(n_core))


def verdict_from_features(concentration, participation_labelfree, bundle_median):
    """Apply the three gates; return (verdict, reason, {gate: passed})."""
    gates = {
        'core_exists (conc>=%.2f)' % CONC_MIN: concentration >= CONC_MIN,
        'bridge_not_hub (part>=%.2f)' % PART_MIN: participation_labelfree >= PART_MIN,
        'bundles_survive (bundle>=%d)' % BUNDLE_MIN: bundle_median >= BUNDLE_MIN,
    }
    core_exists, is_bridge, survive = gates.values()
    hub = not is_bridge
    tiny = not survive
    no_core = not core_exists

    if not hub and not tiny and not no_core:
        return ('HELPS', 'concentrated BRIDGE core + large bundles: removing it '
                'reveals the communities', gates)
    if hub:
        return ('HURTS', 'the core is a HUB (sits inside communities); removing it '
                'strands them', gates)
    if no_core:
        return ('LITTLE / NO EFFECT', 'no concentrated core worth removing', gates)
    return ('HURTS', 'bundles are too small; removing the core OVER-SEGMENTS the '
            'graph', gates)


def diagnose(incidence, set_list, part_list, name='network', seed=42, verbose=True):
    f = measure_labelfree(incidence, set_list, part_list, seed)
    headline, reason, gates = verdict_from_features(
        f['concentration'], f['participation_labelfree'], f['bundle_median'])
    out = dict(name=name, **f, verdict=headline, reason=reason,
               gates={k: bool(v) for k, v in gates.items()})
    if verbose:
        _print_report(out)
    return out


def _print_report(o):
    print(f"\n=== should-I-remove diagnosis: {o['name']} ===")
    print(f"  concentration (top-5% edge share) : {o['concentration']:.2f}   "
          f"[core exists?  need >= {CONC_MIN}]")
    print(f"  participation (label-free, bridge): {o['participation_labelfree']:.2f}   "
          f"[bridge not hub?  need >= {PART_MIN}]")
    print(f"  bundle size (median comps/cont.)  : {o['bundle_median']:.0f}   "
          f"[survive removal?  need >= {BUNDLE_MIN}]")
    print(f"  (detected {o['n_detected_comm']} baseline communities)")
    print(f"  gates: " + "  ".join(f"{'PASS' if v else 'FAIL'} {k}"
                                    for k, v in o['gates'].items()))
    print(f"  --> VERDICT: core removal {o['verdict']}")
    print(f"      reason : {o['reason']}")


def _validate():
    import pandas as pd
    feat = pd.read_csv(ROOT / 'plots/output/benefit_features/features.csv')
    print(f"{'dataset':13s} {'conc':>5} {'part_lf':>7} {'bundle':>6}  "
          f"{'predicted':>18}  {'actual ΔARI':>11}  ok")
    n_ok = 0
    for _, r in feat.iterrows():
        headline, reason, _ = verdict_from_features(
            r['conc_top5'], r['participation_labelfree'], r['bundle_median'])
        pred_helps = headline == 'HELPS'
        actual_helps = r['benefit'] > 0.02
        ok = pred_helps == actual_helps
        n_ok += ok
        print(f"{r['dataset']:13s} {r['conc_top5']:5.2f} "
              f"{r['participation_labelfree']:7.2f} {r['bundle_median']:6.0f}  "
              f"{headline:>18}  {r['benefit']:>+11.3f}  {'OK' if ok else 'XX'}")
    print(f"\nsign concordance: {n_ok}/{len(feat)}")
    print("(rule uses only label-free features -> usable on a new, unlabelled network)")


def _diagnose_dataset(name, seed):
    from core_removal.pipelines.characterize_core import load
    data, _ = load(name, exclude_nonbuilding=(name == 'lego'))
    diagnose(data['incidence'], data['set_list'], data['part_list'], name=name, seed=seed)


def _diagnose_synthetic(regime, seed):
    from synthetic.generators.affiliation_core import generate, REGIMES
    g = generate(seed=seed, **REGIMES[regime])
    diagnose(g['incidence'], g['set_list'], g['part_list'],
             name=f'synthetic:{regime}', seed=42)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', action='store_true',
                    help='apply the rule to all 7 real datasets (instant, from CSV)')
    ap.add_argument('--dataset', help='diagnose one real dataset by re-measuring it')
    ap.add_argument('--synthetic', help='diagnose a generated regime '
                    '(lego/hub/recipes/no_core)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.validate:
        _validate()
    if args.dataset:
        _diagnose_dataset(args.dataset, args.seed)
    if args.synthetic:
        _diagnose_synthetic(args.synthetic, args.seed)
    if not (args.validate or args.dataset or args.synthetic):
        ap.print_help()


if __name__ == '__main__':
    main()
