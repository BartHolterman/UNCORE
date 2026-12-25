import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from utils.load_corporate import load_corporate_bipartite
from core_removal.pipelines.core_removal_nmi import build_graph
from community_detection.methods import louvain_brim
from coreness.pipelines.local_centralization import (
    build_incidence as build_sparse_incidence, local_centralization)

OUT = ROOT / 'corporate' / 'output' / 'degree_vs_bridge'
SEEDS = [0, 1, 2, 3, 4]
NEW_PCTS = [10.0, 20.0]

TARGET = {
    'degree':      'results_barber_lv.csv',
    'k_shell':     'results_rankers_barber_lv.csv',
    'peer_ratio':  'results_rankers_barber_lv.csv',
    'nestedness':  'results_rankers_barber_lv.csv',
    'betweenness': 'results_rankers_betweenness.csv',
    'random':      'results_barber_lv.csv',
}
RANKER_STRATS = ['degree', 'k_shell', 'peer_ratio', 'nestedness', 'betweenness']


def evaluate(set_list, keep_parts, incidence, labels, seed):
    """Run BRIM Louvain on the firm-director graph restricted to keep_parts and score firm communities vs. labels.
    Returns (ARI, NMI, n_communities, LCC fraction); firms with label < 0 are ignored."""
    G = build_graph(set_list, keep_parts, incidence)
    node2c = louvain_brim(G, seed=seed)
    pred = np.array([node2c.get(('u', i), -1) for i in range(len(set_list))])
    m = labels >= 0
    ari = adjusted_rand_score(labels[m], pred[m])
    nmi = normalized_mutual_info_score(labels[m], pred[m])
    largest = max((len(c) for c in nx.connected_components(G)), default=0)
    return ari, nmi, len(set(node2c.values())), largest / max(G.number_of_nodes(), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pcts', type=float, nargs='+', default=NEW_PCTS,
                    help='removal levels to add, in %% of directors')
    ap.add_argument('--strategies', nargs='+', default=RANKER_STRATS,
                    choices=RANKER_STRATS + ['random'],
                    help='which removal strategies to extend (default: the five rankers)')
    args = ap.parse_args()
    new_pcts, strategies = args.pcts, args.strategies

    t0 = time.time()
    data = load_corporate_bipartite(country=None, label_col='Country',
                                    listed_only=True, verbose=False)
    set_list, part_list = data['set_list'], data['part_list']
    incidence, labels = data['incidence'], data['set_theme_labels']
    n = len(part_list)
    print(f"loaded {len(set_list)} firms / {n} directors ({time.time()-t0:.0f}s)", flush=True)

    part_arr = np.asarray(part_list)
    deg = np.zeros(n, dtype=int)
    p2j = {p: j for j, p in enumerate(part_list)}
    for s, ps in incidence.items():
        for p in ps:
            deg[p2j[p]] += 1

    G0 = build_graph(set_list, part_list, incidence)
    cn = nx.core_number(G0)
    kshell = np.array([cn.get(('v', j), 0) for j in range(n)])
    B = build_sparse_incidence(part_list, set_list, incidence)
    lc = local_centralization(B)
    peer = np.nan_to_num(np.asarray(lc['ratio_mean']))
    nest = np.nan_to_num(np.asarray(lc['nestedness']))

    br = pd.read_csv(OUT / 'betw_rank_country.csv').sort_values('betw', ascending=False)
    pset = set(part_list)
    betw_order = [d for d in br['director'].tolist() if d in pset]

    orders = {
        'degree':      part_arr[np.argsort(-deg)].tolist(),
        'k_shell':     part_arr[np.argsort(-kshell)].tolist(),
        'peer_ratio':  part_arr[np.argsort(-peer)].tolist(),
        'nestedness':  part_arr[np.argsort(-nest)].tolist(),
        'betweenness': betw_order,
        'random':      None,
    }
    orders = {k: v for k, v in orders.items() if k in strategies}
    counts = [int(round(p / 100.0 * n)) for p in new_pcts]
    print(f"rankers ready; new counts {counts} (={new_pcts}%) ({time.time()-t0:.0f}s)", flush=True)

    seeds = {}
    for strat, fname in TARGET.items():
        old = pd.read_csv(OUT / fname)
        have = sorted(old.loc[old.strategy == strat, 'seed'].unique().tolist())
        seeds[strat] = have or SEEDS
    print(f"seeds per ranker: {seeds}", flush=True)

    new_rows = {f: [] for f in set(TARGET.values())}
    for strat, order in orders.items():
        for k in counts:
            if order is not None:
                removed = set(order[:k])
                keep = [p for p in part_list if p not in removed]
            for s in seeds[strat]:
                t1 = time.time()
                if order is None:
                    rng = np.random.default_rng(1000 + s)
                    removed = set(rng.choice(part_list, size=k, replace=False))
                    keep = [p for p in part_list if p not in removed]
                ari, nmi, nc, lcc = evaluate(set_list, keep, incidence, labels, s)
                new_rows[TARGET[strat]].append(
                    {'strategy': strat, 'count': k, 'pct': 100 * k / n, 'seed': s,
                     'ARI': ari, 'NMI': nmi, 'n_comm': nc, 'lcc_frac': lcc,
                     'detector': 'barber_lv'})
                print(f"  [{strat:>11}] k={k:>6} ({100*k/n:.0f}%) seed{s} "
                      f"ARI={ari:.4f} LCC={lcc:.3f} ({time.time()-t1:.0f}s)", flush=True)

    for fname, rows in new_rows.items():
        if not rows:
            continue
        path = OUT / fname
        old = pd.read_csv(path, float_precision='round_trip')
        merged = (pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
                  .drop_duplicates(['strategy', 'count', 'seed'], keep='last'))
        merged.to_csv(path, index=False)
        print(f"  wrote {path} ({len(old)} -> {len(merged)} rows)", flush=True)
    print(f"done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
