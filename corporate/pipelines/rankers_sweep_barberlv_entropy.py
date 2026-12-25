import sys, time
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import entropy as sci_entropy
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from utils.load_corporate import load_corporate_bipartite
from core_removal.pipelines.core_removal_nmi import build_graph
from community_detection.methods import louvain_brim

OUT = ROOT / 'corporate' / 'output' / 'degree_vs_bridge'
SEEDS = [0, 1, 2, 3, 4]
COUNTS = [1000, 2500, 5000, 8000, 25000, 50354, 100708, 151061]
STRATEGY = 'theme_entropy'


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
    incidence, labels = data['incidence'], np.asarray(data['set_theme_labels'])
    firm_label = {s: int(l) for s, l in zip(set_list, labels)}
    print(f"loaded {len(set_list)} firms / {len(part_list)} directors, "
          f"{int((labels < 0).sum())} unlabelled firms ({time.time()-t0:.0f}s)", flush=True)

    counts = defaultdict(Counter)
    for firm, persons in incidence.items():
        c = firm_label[firm]
        if c < 0:
            continue
        for p in persons:
            counts[p][c] += 1
    ent = {p: float(sci_entropy(np.fromiter(counts[p].values(), dtype=float)))
           if p in counts else 0.0 for p in part_list}
    order = sorted(part_list, key=lambda p: ent[p], reverse=True)
    n_pos = sum(1 for p in part_list if ent[p] > 0)
    print(f"{STRATEGY}: {n_pos}/{len(part_list)} directors with entropy > 0, "
          f"max {max(ent.values()):.3f} ({time.time()-t0:.0f}s)", flush=True)

    out_csv = OUT / 'results_rankers_entropy_barber_lv.csv'
    rows = []
    for k in COUNTS:
        removed = set(order[:k])
        keep = [p for p in part_list if p not in removed]
        for s in SEEDS:
            t1 = time.time()
            ari, nmi, nc, lcc = evaluate(set_list, keep, incidence, labels, s)
            rows.append({'strategy': STRATEGY, 'count': k,
                         'pct': 100 * k / len(part_list), 'seed': s,
                         'ARI': ari, 'NMI': nmi, 'n_comm': nc,
                         'lcc_frac': lcc, 'detector': 'barber_lv'})
            print(f"  [{STRATEGY}] k={k:>6} seed{s} ARI={ari:.4f} "
                  f"n_comm={nc:>5} LCC={lcc:.3f} ({time.time()-t1:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nsaved {out_csv} (total {time.time()-t0:.0f}s)", flush=True)
    print("CORPORATE-ENTROPY-DONE", flush=True)


if __name__ == '__main__':
    main()
