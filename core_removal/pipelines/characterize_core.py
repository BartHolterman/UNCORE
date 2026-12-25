import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core_removal.pipelines.rewiring_lib import (
    degrees, degree_assortativity, edge_concentration,
    core_parts_by_degree, part_participation, core_participation,
)


DATASETS = ['lego', 'corporate', 'mtg', 'newsgroups', 'recipes',
            'coauthorship', 'protein']


def load(dataset, exclude_nonbuilding=False):
    """Return (bipartite data dict, part-id -> name mapping or None) for a dataset."""
    if dataset == 'lego':
        from utils.load_data import load_lego_bipartite
        d = load_lego_bipartite(verbose=False, exclude_nonbuilding=exclude_nonbuilding)
        names = None
        try:
            pdf = d['parts_df']
            if 'name' in pdf.columns:
                names = dict(zip(pdf['part_num'], pdf['name']))
        except Exception:
            names = None
        return d, names
    if dataset == 'corporate':
        from utils.load_corporate import load_corporate_bipartite
        d = load_corporate_bipartite(country=None, label_col='Country',
                                     listed_only=True, verbose=False)
        return d, None
    if dataset == 'mtg':
        from utils.load_mtg import load_mtg_bipartite
        return load_mtg_bipartite(label='set', verbose=False), None
    if dataset == 'newsgroups':
        from utils.load_newsgroups import load_newsgroups_bipartite
        return load_newsgroups_bipartite(verbose=False), None
    if dataset == 'recipes':
        from utils.load_recipes import load_recipes_bipartite
        return load_recipes_bipartite(verbose=False), None
    if dataset == 'coauthorship':
        from utils.load_arxiv import load_arxiv_bipartite
        return load_arxiv_bipartite(verbose=False), None
    if dataset == 'protein':
        from utils.load_protein import load_protein_bipartite
        return load_protein_bipartite(verbose=False), None
    if dataset in ('movielens', 'pollinators', 'sider', 'debian', 'airports'):
        from utils.load_heldout import LOADERS
        d = LOADERS[dataset](verbose=False)
        return d, d.get('part_names')
    raise ValueError(dataset)


def characterize_one(dataset, top_frac=0.01, baseline_ari=False, exclude_nonbuilding=False):
    """Print and return core statistics (edge concentration, assortativity, label participation
    of the top_frac core) for one dataset."""
    data, names = load(dataset, exclude_nonbuilding=exclude_nonbuilding)
    inc = data['incidence']
    set_list = data['set_list']
    labels = np.asarray(data['set_theme_labels'])
    deg_set, deg_part = degrees(inc)
    n_edges = sum(deg_set.values())
    n_comm_labels = len(set(int(l) for l in labels if l >= 0))

    print(f"\n=== {dataset.upper()} core characterization ===")
    print(f"sets={len(set_list):,}  parts={len(deg_part):,}  edges={n_edges:,}  "
          f"label-communities={n_comm_labels}  "
          f"labelled-sets={int((labels >= 0).sum()):,}/{len(set_list):,}")

    for tf in (0.001, 0.01, 0.05):
        print(f"  concentration top-{tf*100:g}% = {edge_concentration(inc, tf, deg_part):.3f}")

    conc = edge_concentration(inc, 0.01, deg_part)
    rp, rs = degree_assortativity(inc, deg_set, deg_part)
    print(f"  cross-side degree assortativity: pearson={rp:+.3f}  spearman={rs:+.3f}")

    cp_w, ncore = core_participation(inc, set_list, labels, top_frac,
                                     deg_part, weighted=True)
    cp_u, _ = core_participation(inc, set_list, labels, top_frac,
                                 deg_part, weighted=False)
    ceil = 1.0 - 1.0 / max(2, n_comm_labels)
    print(f"  core participation (top-{top_frac*100:g}%, n={ncore}): "
          f"weighted={cp_w:.3f}  unweighted={cp_u:.3f}  "
          f"(ceiling={ceil:.3f} -> normalised weighted={cp_w/ceil:.3f})")

    core = core_parts_by_degree(inc, top_frac, deg_part)
    pp = part_participation(inc, set_list, labels, core, deg_part)
    parts_norm = {p: (pp[p][0] / ceil if not np.isnan(pp[p][0]) else np.nan) for p in core}
    vals = np.array([parts_norm[p] for p in core if not np.isnan(parts_norm[p])])
    bridgey = float((vals >= 0.5).mean()) if vals.size else float('nan')
    median_norm = float(np.median(vals)) if vals.size else float('nan')
    if vals.size:
        print(f"  core parts that are bridge-like (norm participation >=0.5): "
              f"{bridgey*100:.0f}%   (median norm participation={median_norm:.3f})")

    print(f"  -- top-10 core parts by degree --")
    print(f"     {'part':<26s} {'deg':>6s} {'particip':>9s} {'norm':>6s}")
    for p in core[:10]:
        part, keff = pp[p]
        nm = ''
        if names is not None:
            nm = str(names.get(p, ''))[:16]
        label_p = f"{p} {nm}".strip()
        pn = part / ceil if not np.isnan(part) else float('nan')
        print(f"     {label_p:<26s} {deg_part[p]:>6d} {part:>9.3f} {pn:>6.2f}")

    base_ari = float('nan')
    if baseline_ari:
        from core_removal.pipelines.core_removal_nmi import build_graph, evaluate_cell, DETECTORS
        G = build_graph(set_list, data['part_list'], inc)
        det = DETECTORS['barber_lv']
        _, nmi, base_ari, nc = evaluate_cell(G, set_list, labels, lambda g: det(g, seed=42))
        print(f"  baseline (barber_lv, seed42): NMI={nmi:.3f} ARI={base_ari:.3f} n_comm={nc}")
    print()
    return {'dataset': dataset, 'sets': len(set_list), 'parts': len(deg_part),
            'edges': n_edges, 'label_comms': n_comm_labels,
            'concentration_top1pct': conc, 'r_cross_pearson': rp,
            'r_cross_spearman': rs, 'core_participation': cp_w,
            'core_participation_norm': cp_w / ceil, 'frac_bridge_like': bridgey,
            'median_norm_participation': median_norm, 'baseline_ari': base_ari}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=DATASETS + ['all'], default='lego')
    ap.add_argument('--top-frac', type=float, default=0.01,
                    help='core = top this fraction of parts by degree (default 1%%)')
    ap.add_argument('--baseline-ari', action='store_true',
                    help='also run the barber_lv detector once for baseline ARI/NMI')
    ap.add_argument('--out', type=str, default='',
                    help='optional CSV path to write the summary table')
    ap.add_argument('--exclude-nonbuilding', action='store_true',
                    help='LEGO only: characterize the filtered building-sets-only graph')
    args = ap.parse_args()

    todo = DATASETS if args.dataset == 'all' else [args.dataset]
    rows = []
    for ds in todo:
        try:
            rows.append(characterize_one(ds, args.top_frac, args.baseline_ari,
                                         exclude_nonbuilding=args.exclude_nonbuilding))
        except Exception as e:
            print(f"  !! {ds}: {type(e).__name__}: {e}", flush=True)

    if len(rows) > 1:
        import pandas as pd
        df = pd.DataFrame(rows)
        cols = ['dataset', 'concentration_top1pct', 'core_participation_norm',
                'frac_bridge_like', 'r_cross_spearman', 'baseline_ari']
        print("\n=== bridge<->hub portfolio (norm participation: ~1 bridge, ~0 hub) ===")
        print(df[cols].to_string(index=False,
              formatters={c: (lambda v: f"{v:.3f}") for c in cols[1:]}))
        if args.out:
            df.to_csv(args.out, index=False)
            print(f"\nsaved {args.out}")


if __name__ == '__main__':
    main()
