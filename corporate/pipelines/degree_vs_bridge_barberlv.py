import sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import networkx as nx

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from utils.load_corporate import load_corporate_bipartite
from core_removal.pipelines.core_removal_nmi import build_graph
from community_detection.methods import louvain_brim

OUT = ROOT / 'corporate' / 'output' / 'degree_vs_bridge'

SEEDS = [0, 1, 2, 3, 4]
COUNTS = [1000, 2500, 5000, 8000]
DEGREE_EXTRA = [25000]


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
    t0 = time.time()
    data = load_corporate_bipartite(country=None, label_col='Country',
                                    listed_only=True, verbose=False)
    set_list, part_list = data['set_list'], data['part_list']
    incidence, labels = data['incidence'], data['set_theme_labels']
    firm_label = {s: int(l) for s, l in zip(set_list, labels)}
    print(f"loaded {len(set_list)} firms / {len(part_list)} directors "
          f"({time.time()-t0:.0f}s)", flush=True)

    deg = defaultdict(int); span = defaultdict(set)
    for firm, persons in incidence.items():
        c = firm_label[firm]
        for p in persons:
            deg[p] += 1; span[p].add(c)
    span = {p: len(cs) for p, cs in span.items()}
    by_degree = sorted(part_list, key=lambda p: deg[p], reverse=True)
    by_bridge = sorted(part_list, key=lambda p: (span[p], deg[p]), reverse=True)

    rows = []

    def rec(strategy, count, seed, ari, nmi, nc, lcc):
        rows.append({'strategy': strategy, 'count': count,
                     'pct': 100 * count / len(part_list), 'seed': seed,
                     'ARI': ari, 'NMI': nmi, 'n_comm': nc, 'lcc_frac': lcc,
                     'detector': 'barber_lv'})

    for s in SEEDS:
        ari, nmi, nc, lcc = evaluate(set_list, part_list, incidence, labels, s)
        rec('baseline', 0, s, ari, nmi, nc, lcc)
        print(f"  [baseline] seed{s} ARI={ari:.4f} ({time.time()-t0:.0f}s elapsed)",
              flush=True)

    plans = {'degree': (by_degree, COUNTS + DEGREE_EXTRA),
             'bridge': (by_bridge, COUNTS),
             'random': (None,      COUNTS + DEGREE_EXTRA)}
    for strat, (order, counts) in plans.items():
        for k in counts:
            for s in SEEDS:
                t1 = time.time()
                if strat == 'random':
                    rng = np.random.default_rng(1000 + s)
                    removed = set(rng.choice(part_list, size=k, replace=False))
                else:
                    removed = set(order[:k])
                keep = [p for p in part_list if p not in removed]
                ari, nmi, nc, lcc = evaluate(set_list, keep, incidence, labels, s)
                rec(strat, k, s, ari, nmi, nc, lcc)
                print(f"  [{strat:>7}] k={k:>6} seed{s} ARI={ari:.4f} "
                      f"n_comm={nc:>5} LCC={lcc:.3f} ({time.time()-t1:.0f}s)",
                      flush=True)
            pd.DataFrame(rows).to_csv(OUT / 'results_barber_lv.csv', index=False)

    pd.DataFrame(rows).to_csv(OUT / 'results_barber_lv.csv', index=False)
    print(f"\nsaved {OUT/'results_barber_lv.csv'}  (total {time.time()-t0:.0f}s)",
          flush=True)


if __name__ == '__main__':
    main()
