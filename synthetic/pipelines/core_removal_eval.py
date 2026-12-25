import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import entropy as sci_entropy
from sklearn.metrics import (
    normalized_mutual_info_score, adjusted_rand_score, roc_auc_score,
)

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'coreness' / 'pipelines'))
from community_detection.methods import bipartite_louvain, barber_brim, louvain_brim
from local_centralization import build_incidence, local_centralization

DETECTORS = {'plain': bipartite_louvain, 'barber': barber_brim,
             'barber_lv': louvain_brim}

ALL_RANKERS = ['degree', 'theme_spread', 'theme_entropy', 'combined',
               'k_shell', 'peer_ratio', 'nestedness', 'betweenness']
LABEL_FREE  = ['degree', 'k_shell', 'peer_ratio', 'nestedness', 'betweenness']
REMOVAL_PERCENTAGES = [0, 1, 2, 5, 10, 20, 30, 50]


def edges_to_incidence(edges):
    h = defaultdict(set)
    for u, v in edges:
        h[int(u)].add(int(v))
    return dict(h)


def build_graph(u_list, v_keep, incidence):
    """Build a bipartite graph with nodes ('u', i) and ('v', j), keeping only V nodes in v_keep."""
    s2i = {u: i for i, u in enumerate(u_list)}
    p2i = {v: i for i, v in enumerate(v_keep)}
    G = nx.Graph()
    G.add_nodes_from([('u', i) for i in range(len(u_list))], bipartite=0)
    G.add_nodes_from([('v', j) for j in range(len(v_keep))], bipartite=1)
    keep_set = set(v_keep)
    for u, parts in incidence.items():
        if u not in s2i:
            continue
        for v in parts:
            if v in keep_set:
                G.add_edge(('u', s2i[u]), ('v', p2i[v]))
    return G


def compute_label_metrics(incidence, u_labels, v_list):
    """Label-based V scores: degree, number of distinct U labels, label entropy, and their normalized mean."""
    v_to_u_lab = defaultdict(Counter)
    for u, parts in incidence.items():
        lab = int(u_labels[u])
        for v in parts:
            v_to_u_lab[v][lab] += 1

    rows = []
    for v in v_list:
        cnt = v_to_u_lab.get(v, Counter())
        n = sum(cnt.values())
        if n == 0:
            rows.append({'v': v, 'degree': 0, 'theme_spread': 0, 'theme_entropy': 0.0})
            continue
        probs = np.array(list(cnt.values()), dtype=float) / n
        rows.append({
            'v': v,
            'degree': n,
            'theme_spread': len(cnt),
            'theme_entropy': float(sci_entropy(probs)),
        })
    df = pd.DataFrame(rows).set_index('v')

    def _norm(s):
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn) if mx > mn else s * 0.0
    df['combined'] = (_norm(df['degree'])
                      + _norm(df['theme_spread'])
                      + _norm(df['theme_entropy'])) / 3.0
    return df


def compute_structural_metrics(incidence, u_list, v_list, G_baseline):
    """Label-free V scores: k-shell, local-centralization peer ratio and nestedness, betweenness."""
    B = build_incidence(v_list, u_list, incidence)
    lc = local_centralization(B)
    lc.index = v_list

    cn = nx.core_number(G_baseline)
    v2j = {v: j for j, v in enumerate(v_list)}
    k_shell = pd.Series({v: cn.get(('v', v2j[v]), 0) for v in v_list})

    import igraph as ig
    nodes = list(G_baseline.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    edges = [(idx[a], idx[b]) for a, b in G_baseline.edges()]
    g = ig.Graph(n=len(nodes), edges=edges, directed=False)
    bc = g.betweenness()
    betweenness = pd.Series({v: bc[idx[('v', v2j[v])]] for v in v_list})

    return pd.DataFrame({
        'k_shell':    k_shell,
        'peer_ratio': lc['ratio_mean'],
        'nestedness': lc['nestedness'],
        'betweenness': betweenness,
    })


def compute_bridge_stats(incidence, u_labels, v_list):
    """Per V node: degree and bridge edges (edges to U outside its majority label); also returns total bridges."""
    v_comm = defaultdict(Counter)
    for u, parts in incidence.items():
        lab = int(u_labels[u])
        for v in parts:
            v_comm[v][lab] += 1
    deg, bridge = {}, {}
    for v in v_list:
        cnt = v_comm.get(v, Counter())
        d = sum(cnt.values())
        deg[v] = d
        bridge[v] = (d - max(cnt.values())) if d else 0
    df = pd.DataFrame({'degree_v': pd.Series(deg), 'bridge_v': pd.Series(bridge)})
    df = df.reindex(v_list).fillna(0).astype(int)
    return df, int(df['bridge_v'].sum())


def run_core_removal_eval(incidence, u_labels, is_core_v,
                          removal_pcts=REMOVAL_PERCENTAGES,
                          rankers=ALL_RANKERS,
                          detector=bipartite_louvain):
    """Remove each ranker's top V nodes and rerun detection; returns (recovery_rows, coreid_rows).
    coreid_rows score how well each ranker finds the planted core (precision@k, AUC)."""
    u_list = sorted(incidence.keys())
    v_list = sorted({v for parts in incidence.values() for v in parts})
    n_v = len(v_list)
    truth_u = np.array([int(u_labels[u]) for u in u_list])

    G_baseline = build_graph(u_list, v_list, incidence)

    metric_df = compute_label_metrics(incidence, u_labels, v_list).join(
        compute_structural_metrics(incidence, u_list, v_list, G_baseline))
    metric_df = metric_df.reindex(v_list).fillna(0.0)

    bridge_df, total_bridge = compute_bridge_stats(incidence, u_labels, v_list)

    removal_plan = []
    seen = set()
    for pct in removal_pcts:
        n_remove = int(round(pct / 100.0 * n_v))
        if n_remove >= n_v or n_remove in seen:
            continue
        seen.add(n_remove)
        removal_plan.append((pct, n_remove))

    recovery_rows = []

    mapping = detector(G_baseline)
    pred_u = np.array([mapping.get(('u', i), -1) for i in range(len(u_list))])
    base_nmi = normalized_mutual_info_score(truth_u, pred_u)
    base_ari = adjusted_rand_score(truth_u, pred_u)
    base_ncomm = len(set(mapping.values()))
    for r in rankers:
        recovery_rows.append({
            'ranker': r, 'pct_removed': 0.0, 'n_removed': 0,
            'n_v_remaining': n_v, 'NMI_U': base_nmi, 'ARI_U': base_ari,
            'n_communities': base_ncomm,
            'n_edges_removed': 0, 'n_bridge_removed': 0,
            'frac_removed_is_bridge': 0.0, 'frac_total_bridges_removed': 0.0,
            'total_bridge_edges': total_bridge,
        })

    for r in rankers:
        ranked_v = metric_df[r].sort_values(ascending=False).index.tolist()
        for pct, n_remove in removal_plan:
            if n_remove == 0:
                continue
            removed = set(ranked_v[:n_remove])
            keep = [v for v in v_list if v not in removed]
            G = build_graph(u_list, keep, incidence)
            mapping = detector(G)
            pred_u = np.array([mapping.get(('u', i), -1) for i in range(len(u_list))])
            rem = list(removed)
            n_edges_rm = int(bridge_df.loc[rem, 'degree_v'].sum())
            n_bridge_rm = int(bridge_df.loc[rem, 'bridge_v'].sum())
            recovery_rows.append({
                'ranker': r, 'pct_removed': float(pct), 'n_removed': n_remove,
                'n_v_remaining': len(keep),
                'NMI_U': normalized_mutual_info_score(truth_u, pred_u),
                'ARI_U': adjusted_rand_score(truth_u, pred_u),
                'n_communities': len(set(mapping.values())),
                'n_edges_removed': n_edges_rm, 'n_bridge_removed': n_bridge_rm,
                'frac_removed_is_bridge': n_bridge_rm / n_edges_rm if n_edges_rm else 0.0,
                'frac_total_bridges_removed': n_bridge_rm / total_bridge if total_bridge else 0.0,
                'total_bridge_edges': total_bridge,
            })

    y_true = np.array([bool(is_core_v[v]) for v in v_list])
    k = int(y_true.sum())
    coreid_rows = []
    for r in rankers:
        if k == 0 or k == n_v:
            coreid_rows.append({
                'ranker': r, 'true_core_size': k, 'n_v_total': n_v,
                'precision_at_k': np.nan, 'recall_at_k': np.nan, 'auc': np.nan,
            })
            continue
        y_score = metric_df[r].reindex(v_list).fillna(0.0).values
        top_k_idx = np.argsort(-y_score)[:k]
        n_hits = int(y_true[top_k_idx].sum())
        try:
            auc = float(roc_auc_score(y_true, y_score))
        except ValueError:
            auc = np.nan
        coreid_rows.append({
            'ranker': r, 'true_core_size': k, 'n_v_total': n_v,
            'precision_at_k': n_hits / k, 'recall_at_k': n_hits / k, 'auc': auc,
        })

    return recovery_rows, coreid_rows
