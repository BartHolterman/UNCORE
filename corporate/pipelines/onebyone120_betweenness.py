import os, sys, time, random
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import networkx as nx
import igraph as ig

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from utils.load_corporate import load_corporate_bipartite
from core_removal.pipelines.core_removal_nmi import build_graph
from community_detection.methods import louvain_brim

OUT = ROOT / 'corporate' / 'output' / 'degree_vs_bridge'
SEEDS = [0, 1, 2, 3]
MAX_REMOVE = int(os.environ.get('MAX_REMOVE', 120))
PIVOTS = int(os.environ.get('PIVOTS', 10000))
LABELS = os.environ.get('LABELS', 'City,Country').split(',')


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


def betweenness_rank(set_list, part_list, incidence):
    """Approximate betweenness of each director in the full graph, from PIVOTS random source nodes."""
    G = build_graph(set_list, part_list, incidence)
    nodes = list(G.nodes()); idx = {n: i for i, n in enumerate(nodes)}
    edges = [(idx[a], idx[b]) for a, b in G.edges()]
    g = ig.Graph(n=len(nodes), edges=edges, directed=False)
    V = g.vcount()
    srcs = random.Random(0).sample(range(V), min(PIVOTS, V))
    bc = g.betweenness(sources=srcs)
    return {part_list[j]: bc[idx[('v', j)]] for j in range(len(part_list))}


def main():
    for label_col in LABELS:
        t0 = time.time()
        data = load_corporate_bipartite(country=None, label_col=label_col,
                                        listed_only=True, verbose=False)
        set_list, part_list = data['set_list'], data['part_list']
        incidence, labels = data['incidence'], data['set_theme_labels']
        firm_label = {s: int(l) for s, l in zip(set_list, labels)}
        deg = defaultdict(int); span = defaultdict(set)
        for firm, persons in incidence.items():
            c = firm_label[firm]
            for p in persons:
                deg[p] += 1; span[p].add(c)
        span = {p: len(cs) for p, cs in span.items()}
        print(f"[{label_col}] loaded {len(set_list)} firms / {len(part_list)} "
              f"directors ({time.time()-t0:.0f}s)", flush=True)

        cache = OUT / f"betw_rank_{label_col.lower()}.csv"
        if cache.exists():
            br = pd.read_csv(cache)
            betw = dict(zip(br['director'], br['betw']))
            print(f"[{label_col}] loaded cached betweenness ranking "
                  f"({len(betw)} directors)", flush=True)
        else:
            tb = time.time()
            betw = betweenness_rank(set_list, part_list, incidence)
            pd.DataFrame({'director': list(betw),
                          'betw': list(betw.values()),
                          'deg': [deg[p] for p in betw],
                          'span': [span[p] for p in betw]}).to_csv(cache, index=False)
            print(f"[{label_col}] computed betweenness ({PIVOTS} pivots, "
                  f"{time.time()-tb:.0f}s) -> {cache}", flush=True)
        by_betw = sorted(part_list, key=lambda p: betw.get(p, 0.0), reverse=True)

        rows = []
        CSV = OUT / f"results_onebyone120_{label_col.lower()}_betw.csv"

        def rec(count, seed, rid, ari, nmi, nc, lcc):
            rows.append({'strategy': 'betweenness', 'count': count, 'seed': seed,
                         'removed_id': rid, 'removed_span': span.get(rid, ''),
                         'removed_deg': deg.get(rid, ''), 'removed_betw': betw.get(rid, ''),
                         'ARI': ari, 'NMI': nmi, 'n_comm': nc, 'lcc_frac': lcc,
                         'detector': 'barber_lv'})

        for s in SEEDS:
            ari, nmi, nc, lcc = evaluate(set_list, part_list, incidence, labels, s)
            rec(0, s, '', ari, nmi, nc, lcc)
            print(f"[{label_col}] [baseline] seed{s} ARI={ari:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

        for k in range(1, MAX_REMOVE + 1):
            removed = set(by_betw[:k])
            keep = [p for p in part_list if p not in removed]
            last = by_betw[k - 1]
            for s in SEEDS:
                t1 = time.time()
                ari, nmi, nc, lcc = evaluate(set_list, keep, incidence, labels, s)
                rec(k, s, last, ari, nmi, nc, lcc)
                print(f"[{label_col}] [betw] k={k:>3} seed{s} ARI={ari:.4f} "
                      f"betw={betw.get(last):.0f} span={span.get(last)} deg={deg.get(last)} "
                      f"n_comm={nc} ({time.time()-t1:.0f}s | {(time.time()-t0)/60:.0f}m)",
                      flush=True)
            pd.DataFrame(rows).to_csv(CSV, index=False)

        pd.DataFrame(rows).to_csv(CSV, index=False)
        print(f"[{label_col}] saved {CSV} (total {(time.time()-t0)/60:.0f} min)",
              flush=True)


if __name__ == '__main__':
    main()
