import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.label_support import (load_with_label, degree_order, picks,
                                                   SIBLINGS, MAIN, HELDOUT)
from core_removal.pipelines.core_removal_nmi import build_graph, DETECTORS
from core_removal.pipelines.qb_sweep import q_config, residual_incidence
from community_detection.methods import barber_modularity

OUT = ROOT / 'core_removal' / 'output' / 'core_vs_periphery'
FIXED_PCT = 5.0
GRAPHS = ('full', 'core', 'periphery')


def levels_for(dataset, pick):
    """Removal levels to run: FIXED_PCT plus the dataset's cut-off pick if it differs."""
    lv = [FIXED_PCT]
    if pick not in (None, 0.0, FIXED_PCT):
        lv.append(float(pick))
    return lv


def run(dataset, seeds, config_reps, levels=None):
    """Detect communities on the full graph, the top-degree core alone and the periphery alone;
    save structure (Q_B, abs_Q), label agreement and partition-agreement tables."""
    t_load = time.time()
    data, lab0, _ = load_with_label(dataset, 'primary')
    labels = {'primary': lab0}
    for sib in SIBLINGS.get(dataset, []):
        _, lab, _ = load_with_label(dataset, sib)
        labels[sib] = lab
    inc, set_list, part_list = data['incidence'], data['set_list'], data['part_list']
    order = degree_order(data, part_list)
    pick = picks().get(dataset)
    if levels is None:
        levels = levels_for(dataset, pick)
    seed_list = list(range(42, 42 + seeds))
    det = DETECTORS['barber_lv']
    n_objects = len(set_list)
    print(f'[{dataset}] {n_objects:,} objects x {len(part_list):,} items, labels {list(labels)}, '
          f'cut-off pick {pick}, levels {levels} (load {time.time() - t_load:.0f}s)', flush=True)
    (OUT / 'partitions').mkdir(parents=True, exist_ok=True)
    structure, label_rows, agreement = [], [], []

    def one_graph(name, keep, level, pct):
        t0 = time.time()
        G = build_graph(set_list, keep, inc)
        alive = sum(1 for i in range(n_objects) if G.degree(('u', i)) > 0)
        preds, qbs, ncs = [], [], []
        for s in seed_list:
            mp = det(G, seed=s)
            preds.append(np.array([mp[('u', i)] for i in range(n_objects)], dtype=np.int32))
            qbs.append(barber_modularity(G, mp))
            ncs.append(len(set(mp.values())))
        qcs = q_config(set_list, keep, residual_incidence(inc, set(keep)), det, config_reps,
                       7000 + int(pct * 10) + {'full': 0, 'core': 100, 'periphery': 200}[name])
        preds = np.stack(preds)
        np.save(OUT / 'partitions' / f'{dataset}_{level}_{name}.npy', preds)
        row = {'dataset': dataset, 'level': level, 'pct_removed': pct, 'graph': name,
               'n_items': len(keep), 'n_edges': G.number_of_edges(), 'n_objects_alive': alive,
               'n_comm': float(np.mean(ncs)), 'Q_B': float(np.mean(qbs)),
               'Q_B_std': float(np.std(qbs, ddof=1)) if seeds > 1 else 0.0,
               'Q_config': float(np.mean(qcs)),
               'Q_config_std': float(np.std(qcs, ddof=1)) if config_reps > 1 else 0.0,
               'abs_Q': float(np.mean(qbs) - np.mean(qcs)), 'n_seeds': seeds,
               'n_config': config_reps, 'seconds': round(time.time() - t0, 1)}
        structure.append(row)
        msg = []
        for lname, lab in labels.items():
            m = lab >= 0
            aris = [adjusted_rand_score(lab[m], p[m]) for p in preds]
            nmis = [normalized_mutual_info_score(lab[m], p[m]) for p in preds]
            label_rows.append({'dataset': dataset, 'level': level, 'pct_removed': pct, 'graph': name,
                               'label': lname, 'ARI': float(np.mean(aris)),
                               'ARI_std': float(np.std(aris, ddof=1)) if seeds > 1 else 0.0,
                               'NMI': float(np.mean(nmis)),
                               'NMI_std': float(np.std(nmis, ddof=1)) if seeds > 1 else 0.0})
            msg.append(f'{lname} ARI {np.mean(aris):.3f}/NMI {np.mean(nmis):.3f}')
        print(f'  [{dataset} {level:>4s} {name:9s}] edges {row["n_edges"]:>9,} alive {alive:>6,} '
              f'n_comm {row["n_comm"]:6.0f} Q_B {row["Q_B"]:.3f} Q_cfg {row["Q_config"]:.3f} '
              f'absQ {row["abs_Q"]:+.3f} | ' + ' | '.join(msg) + f' | {row["seconds"]}s', flush=True)
        del G
        gc.collect()
        return preds

    def save():
        pd.DataFrame(structure).to_csv(OUT / f'{dataset}_structure.csv', index=False)
        pd.DataFrame(label_rows).to_csv(OUT / f'{dataset}_labels.csv', index=False)
        pd.DataFrame(agreement).to_csv(OUT / f'{dataset}_agreement.csv', index=False)

    full_preds = one_graph('full', part_list, 'full', 0.0)
    save()
    for pct in levels:
        level = f'{pct:g}'
        n_remove = int(round(pct / 100.0 * len(part_list)))
        core = order[:n_remove]
        core_set = set(core)
        periphery = [p for p in part_list if p not in core_set]
        cp = one_graph('core', core, level, pct)
        pp = one_graph('periphery', periphery, level, pct)
        for a, b, pa, pb in (('core', 'periphery', cp, pp), ('full', 'core', full_preds, cp),
                             ('full', 'periphery', full_preds, pp)):
            vals = [adjusted_rand_score(x, y) for x, y in zip(pa, pb)]
            agreement.append({'dataset': dataset, 'level': level, 'pct_removed': pct,
                              'graph_a': a, 'graph_b': b, 'ARI': float(np.mean(vals)),
                              'ARI_std': float(np.std(vals, ddof=1)) if seeds > 1 else 0.0})
        print(f'  [{dataset} {level:>4s}] partition agreement core~periphery {agreement[-3]["ARI"]:.3f}, '
              f'full~core {agreement[-2]["ARI"]:.3f}, full~periphery {agreement[-1]["ARI"]:.3f}', flush=True)
        save()
    print(f'[{dataset}] DONE -> {OUT}', flush=True)


def summary():
    """Merge the per-dataset CSVs and write the combined markdown table."""
    order = {d: i for i, d in enumerate(MAIN + HELDOUT)}
    def per_dataset(kind):
        files = [f for f in sorted(OUT.glob(f'*_{kind}.csv')) if not f.name.startswith('core_vs_periphery_')]
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    S, L, A = per_dataset('structure'), per_dataset('labels'), per_dataset('agreement')
    for df in (S, L, A):
        df['_o'] = df.dataset.map(order)
    S = S.sort_values(['_o', 'pct_removed', 'graph']).drop(columns='_o')
    L = L.sort_values(['_o', 'pct_removed', 'graph', 'label']).drop(columns='_o')
    A = A.sort_values(['_o', 'pct_removed']).drop(columns='_o')
    S.to_csv(OUT / 'core_vs_periphery_structure.csv', index=False)
    L.to_csv(OUT / 'core_vs_periphery_labels.csv', index=False)
    A.to_csv(OUT / 'core_vs_periphery_agreement.csv', index=False)
    pk = picks()
    lines = ['## Structure of each half (label-free): abs_Q = Q_B − Q_config', '',
             '| network | level | core edge share | abs_Q full | abs_Q core | abs_Q periphery | '
             'objects alive in core / periphery | agreement core~periphery | full~core | full~periphery |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for ds in [d for d in MAIN + HELDOUT if d in set(S.dataset)]:
        s = S[S.dataset == ds]
        full = s[s.graph == 'full'].iloc[0]
        for lvl in [l for l in s.level.unique() if l != 'full']:
            c = s[(s.level == lvl) & (s.graph == 'core')].iloc[0]
            p = s[(s.level == lvl) & (s.graph == 'periphery')].iloc[0]
            a = A[(A.dataset == ds) & (A.level.astype(str) == str(lvl))].set_index(['graph_a', 'graph_b'])
            tag = f'{lvl} %' + (' (pick)' if float(lvl) == pk.get(ds) and float(lvl) != FIXED_PCT else '')
            lines.append(f"| {ds} | {tag} | {c.n_edges / full.n_edges:.2f} | {full.abs_Q:.3f} | {c.abs_Q:.3f} | "
                         f"{p.abs_Q:.3f} | {c.n_objects_alive / full.n_objects_alive:.2f} / "
                         f"{p.n_objects_alive / full.n_objects_alive:.2f} | "
                         f"{a.loc[('core', 'periphery'), 'ARI']:.3f} | {a.loc[('full', 'core'), 'ARI']:.3f} | "
                         f"{a.loc[('full', 'periphery'), 'ARI']:.3f} |")
    lines += ['', '## Agreement of each reference grouping with each partition (ARI, NMI in brackets)', '',
              '| network | label | level | full | core-only | periphery-only |', '|---|---|---|---|---|---|']
    for ds in [d for d in MAIN + HELDOUT if d in set(L.dataset)]:
        l = L[L.dataset == ds]
        for lab in l.label.unique():
            f = l[(l.graph == 'full') & (l.label == lab)].iloc[0]
            for lvl in [x for x in l.level.unique() if x != 'full']:
                c = l[(l.level == lvl) & (l.graph == 'core') & (l.label == lab)].iloc[0]
                p = l[(l.level == lvl) & (l.graph == 'periphery') & (l.label == lab)].iloc[0]
                tag = f'{lvl} %' + (' (pick)' if float(lvl) == pk.get(ds) and float(lvl) != FIXED_PCT else '')
                lines.append(f"| {ds} | {lab} | {tag} | {f.ARI:.3f} ({f.NMI:.2f}) | {c.ARI:.3f} ({c.NMI:.2f}) | "
                             f"{p.ARI:.3f} ({p.NMI:.2f}) |")
    (OUT / 'core_vs_periphery_table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--config-reps', type=int, default=5)
    ap.add_argument('--levels', default=None, help='removal %% levels (default: 5 and the cut-off pick)')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.summary:
        summary()
        return
    if not a.dataset:
        ap.error('--dataset or --summary')
    levels = [float(x) for x in a.levels.split(',')] if a.levels else None
    run(a.dataset, a.seeds, a.config_reps, levels)


if __name__ == '__main__':
    main()
