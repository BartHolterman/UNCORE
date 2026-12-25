import sys, time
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

OUT = ROOT / 'corporate' / 'output' / 'degree_vs_bridge'
SEEDS = [0, 1, 2, 3]
COUNTS = [1000, 2500, 5000, 8000, 25000]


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
    print(f"loaded {len(set_list)} firms / {len(part_list)} directors "
          f"({time.time()-t0:.0f}s)", flush=True)

    cache = OUT / 'betw_rank_country.csv'
    br = pd.read_csv(cache).sort_values('betw', ascending=False)
    order = br['director'].tolist()
    pset = set(part_list)
    assert all(d in pset for d in order[:max(COUNTS)]), "cache directors misaligned with load"
    print(f"loaded betweenness ranking ({len(order)} directors) ({time.time()-t0:.0f}s)",
          flush=True)

    rows = []
    for k in COUNTS:
        removed = set(order[:k])
        keep = [p for p in part_list if p not in removed]
        for s in SEEDS:
            t1 = time.time()
            ari, nmi, nc, lcc = evaluate(set_list, keep, incidence, labels, s)
            rows.append({'strategy': 'betweenness', 'count': k,
                         'pct': 100 * k / len(part_list), 'seed': s,
                         'ARI': ari, 'NMI': nmi, 'n_comm': nc,
                         'lcc_frac': lcc, 'detector': 'barber_lv'})
            print(f"  [betweenness] k={k:>6} seed{s} ARI={ari:.4f} "
                  f"LCC={lcc:.3f} ({time.time()-t1:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'results_rankers_betweenness.csv', index=False)

    pd.DataFrame(rows).to_csv(OUT / 'results_rankers_betweenness.csv', index=False)
    print(f"\nsaved {OUT/'results_rankers_betweenness.csv'} "
          f"(total {time.time()-t0:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
