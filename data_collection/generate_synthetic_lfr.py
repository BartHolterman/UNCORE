import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUTPUT_ROOT  = PROJECT_ROOT / 'data' / 'synthetic_lfr'

N_U          = 200
N_V          = 300
TAU_DEG_U    = 2.5
TAU_DEG_V    = 2.5
TAU_COMM     = 1.5
AVG_DEG_U    = 8
MIN_DEG_U    = 2
MAX_DEG_U    = 25
MIN_COMM_U   = 20
MAX_COMM_U   = 80

MIX_RATIOS   = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
N_TRIALS     = 3

N_CORE_V_VALUES  = [0, 5, 20, 50, 100]
CORE_ATTACH_FRAC = 0.9


def powerlaw_ints(n, tau, xmin, xmax, rng):
    """Draw n integers from a power law with exponent tau on [xmin, xmax] (inverse-CDF sampling)."""
    r = rng.random(n)
    exp = 1.0 - tau
    xmin_f, xmax_f = float(xmin), float(xmax)
    xs = (r * (xmax_f ** exp - xmin_f ** exp) + xmin_f ** exp) ** (1.0 / exp)
    return np.clip(np.round(xs).astype(int), xmin, xmax)


def community_sizes(n, tau, smin, smax, rng):
    """Power-law community sizes summing to n; a remainder smaller than smin is merged into the last community."""
    sizes = []
    total = 0
    while total < n:
        s = int(powerlaw_ints(1, tau, smin, smax, rng)[0])
        if total + s > n:
            s = n - total
            if s < smin and sizes:
                sizes[-1] += s
                break
        sizes.append(s)
        total += s
    return sizes


def generate_one(n_u, n_v, tau_deg_u, tau_deg_v, tau_comm, mu,
                 avg_deg_u, min_deg_u, max_deg_u,
                 min_comm, max_comm, seed,
                 n_core_v=0, core_attach_frac=0.7,
                 core_mode='bridge', hub_share=0.8, label_noise=0.0):
    """Bipartite LFR graph with mixing mu, plus n_core_v extra V core nodes: 'bridge' cores attach to random U nodes,
    'hub' cores take a hub_share of their community's internal edges. Returns (edges, u_labels, v_labels, K, is_core_v)."""
    rng = np.random.default_rng(seed)

    u_sizes = community_sizes(n_u, tau_comm, min_comm, max_comm, rng)
    K = len(u_sizes)

    v_sizes = np.maximum(1, np.floor(np.array(u_sizes) / n_u * n_v).astype(int)).tolist()
    diff = n_v - sum(v_sizes)
    for i in range(abs(diff)):
        v_sizes[i % K] += int(np.sign(diff))

    u_labels = np.repeat(np.arange(K), u_sizes)
    v_labels = np.repeat(np.arange(K), v_sizes)

    u_deg = powerlaw_ints(n_u, tau_deg_u, min_deg_u, max_deg_u, rng)
    u_deg = np.clip(np.round(u_deg * avg_deg_u / u_deg.mean()).astype(int),
                    min_deg_u, max_deg_u)
    m_total = int(u_deg.sum())

    avg_deg_v = m_total / n_v
    max_deg_v = int(max(5, avg_deg_v * 4))
    v_deg = powerlaw_ints(n_v, tau_deg_v, 1, max_deg_v, rng)
    v_deg = np.clip(np.round(v_deg * avg_deg_v / max(v_deg.mean(), 1)).astype(int),
                    1, max_deg_v)

    delta = m_total - int(v_deg.sum())
    attempts = 0
    while delta != 0 and attempts < 10 * n_v:
        i = int(rng.integers(0, n_v))
        if delta > 0:
            v_deg[i] += 1
            delta -= 1
        elif v_deg[i] > 1:
            v_deg[i] -= 1
            delta += 1
        attempts += 1

    u_int = np.round((1.0 - mu) * u_deg).astype(int)
    u_ext = u_deg - u_int
    v_int = np.round((1.0 - mu) * v_deg).astype(int)
    v_ext = v_deg - v_int

    edges = set()

    hub_comm = hubs_by_comm = None
    if core_mode == 'hub' and n_core_v > 0:
        hub_comm = np.array([c % K for c in range(n_core_v)])
        hubs_by_comm = {c: [n_v + i for i in range(n_core_v) if hub_comm[i] == c]
                        for c in range(K)}

    for c in range(K):
        u_nodes_c = np.where(u_labels == c)[0]
        v_nodes_c = np.where(v_labels == c)[0]
        if hubs_by_comm and hubs_by_comm.get(c):
            hubs_c = hubs_by_comm[c]
            to_hub = rng.binomial(u_int[u_nodes_c], hub_share)
            for j, u in enumerate(u_nodes_c):
                for _ in range(int(to_hub[j])):
                    h = hubs_c[int(rng.integers(len(hubs_c)))]
                    edges.add((int(u), int(h)))
            u_stubs = np.repeat(u_nodes_c, u_int[u_nodes_c] - to_hub)
        else:
            u_stubs = np.repeat(u_nodes_c, u_int[u_nodes_c])
        v_stubs = np.repeat(v_nodes_c, v_int[v_nodes_c])
        m = min(len(u_stubs), len(v_stubs))
        if m == 0:
            continue
        rng.shuffle(u_stubs)
        rng.shuffle(v_stubs)
        for u, v in zip(u_stubs[:m], v_stubs[:m]):
            edges.add((int(u), int(v)))

    u_ext_stubs = np.repeat(np.arange(n_u), u_ext)
    v_ext_stubs = np.repeat(np.arange(n_v), v_ext)
    m = min(len(u_ext_stubs), len(v_ext_stubs))
    if m > 0:
        rng.shuffle(u_ext_stubs)
        rng.shuffle(v_ext_stubs)
        for u, v in zip(u_ext_stubs[:m], v_ext_stubs[:m]):
            u, v = int(u), int(v)
            if u_labels[u] != v_labels[v] and (u, v) not in edges:
                edges.add((u, v))
                continue
            for _ in range(30):
                vv = int(rng.integers(0, n_v))
                if v_labels[vv] != u_labels[u] and (u, vv) not in edges:
                    edges.add((u, vv))
                    break

    is_core_v = np.zeros(n_v, dtype=bool)
    if core_mode == 'bridge' and n_core_v > 0 and core_attach_frac > 0:
        for i in range(n_core_v):
            core_v_id = n_v + i
            n_attach = int(rng.binomial(n_u, core_attach_frac))
            if n_attach == 0:
                continue
            attach_u = rng.choice(n_u, size=n_attach, replace=False)
            for u in attach_u:
                edges.add((int(u), int(core_v_id)))
        core_labels = rng.integers(0, K, size=n_core_v)
        v_labels = np.concatenate([v_labels, core_labels])
        is_core_v = np.concatenate([is_core_v, np.ones(n_core_v, dtype=bool)])
    elif core_mode == 'hub' and n_core_v > 0:
        v_labels = np.concatenate([v_labels, hub_comm])
        is_core_v = np.concatenate([is_core_v, np.ones(n_core_v, dtype=bool)])

    if label_noise > 0:
        u_labels = u_labels.copy()
        n_flip = int(round(label_noise * n_u))
        if n_flip > 0:
            flip_idx = rng.choice(n_u, size=n_flip, replace=False)
            u_labels[flip_idx] = rng.integers(0, K, size=n_flip)

    return sorted(edges), u_labels, v_labels, K, is_core_v


def compute_bipartite_rho(edges, n_u, n_v, is_core_v):
    """Core-periphery rho: Pearson correlation over all U x V pairs between edge presence and the V node being core."""
    m = len(edges)
    if m == 0 or n_u == 0 or n_v == 0:
        return 0.0
    c_bar = is_core_v.mean()
    if c_bar in (0.0, 1.0):
        return 0.0
    p_bar = m / (n_u * n_v)
    if p_bar in (0.0, 1.0):
        return 0.0
    m_core = sum(1 for (_, v) in edges if is_core_v[v])
    numerator = m_core - c_bar * m
    denom = n_u * n_v * np.sqrt(p_bar * (1 - p_bar) * c_bar * (1 - c_bar))
    return float(numerator / denom)


def save_one(out_dir, edges, u_labels, v_labels, K, params, is_core_v):
    """Write edges.csv, ground_truth.csv and metadata.json to out_dir; returns the core-periphery rho."""
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(edges, columns=['u', 'v']).to_csv(
        os.path.join(out_dir, 'edges.csv'), index=False)

    truth = pd.DataFrame({
        'node_id':   np.concatenate([np.arange(len(u_labels)),
                                     np.arange(len(v_labels))]),
        'side':      ['U'] * len(u_labels) + ['V'] * len(v_labels),
        'community': np.concatenate([u_labels, v_labels]),
        'is_core':   np.concatenate([np.zeros(len(u_labels), dtype=bool),
                                     is_core_v]).astype(int),
    })
    truth.to_csv(os.path.join(out_dir, 'ground_truth.csv'), index=False)

    rho_cp = compute_bipartite_rho(edges, len(u_labels), len(v_labels), is_core_v)

    meta = dict(params)
    meta['K_true']  = int(K)
    meta['n_u']     = int(len(u_labels))
    meta['n_v']     = int(len(v_labels))
    meta['n_edges'] = int(len(edges))
    meta['rho_cp']  = rho_cp
    with open(os.path.join(out_dir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return rho_cp


def _run_main_sweep():
    print("=" * 70)
    print("GENERATING BIPARTITE LFR GRAPHS")
    print("=" * 70)
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Sweep: {len(MIX_RATIOS)} mu x {len(N_CORE_V_VALUES)} core x {N_TRIALS} trials = "
          f"{len(MIX_RATIOS) * len(N_CORE_V_VALUES) * N_TRIALS} graphs")
    print()

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    manifest_rows = []

    for mu in MIX_RATIOS:
        for n_core_v in N_CORE_V_VALUES:
            for trial in range(N_TRIALS):
                seed = 7000 * trial + int(mu * 10000) + 13 * n_core_v
                folder = (f"mu_{mu:.3f}_core_{n_core_v}"
                          f"_att_{CORE_ATTACH_FRAC:.2f}_trial_{trial}")
                out_dir = os.path.join(OUTPUT_ROOT, folder)

                meta_path = os.path.join(out_dir, 'metadata.json')
                if os.path.exists(meta_path):
                    with open(meta_path) as f:
                        meta = json.load(f)
                    if 'rho_cp' in meta:
                        print(f"  [skip] {folder}")
                        manifest_rows.append({
                            'folder': folder, 'mu': mu, 'trial': trial, 'seed': seed,
                            'n_u': meta['n_u'], 'n_v': meta['n_v'],
                            'n_core_v': meta.get('n_core_v', 0),
                            'rho_cp': meta['rho_cp'],
                            'n_edges': meta['n_edges'], 'K_true': meta['K_true'],
                        })
                        continue

                print(f"  generating {folder}...", end=' ', flush=True)
                edges, u_lab, v_lab, K, is_core_v = generate_one(
                    N_U, N_V, TAU_DEG_U, TAU_DEG_V, TAU_COMM, mu,
                    AVG_DEG_U, MIN_DEG_U, MAX_DEG_U,
                    MIN_COMM_U, MAX_COMM_U, seed,
                    n_core_v=n_core_v, core_attach_frac=CORE_ATTACH_FRAC,
                )
                params = {
                    'mu': mu, 'trial': trial, 'seed': seed,
                    'n_u': N_U, 'n_v': N_V,
                    'tau_deg_u': TAU_DEG_U, 'tau_deg_v': TAU_DEG_V,
                    'tau_comm':  TAU_COMM,
                    'avg_deg_u': AVG_DEG_U,
                    'min_deg_u': MIN_DEG_U, 'max_deg_u': MAX_DEG_U,
                    'min_comm_u': MIN_COMM_U, 'max_comm_u': MAX_COMM_U,
                    'n_core_v': n_core_v,
                    'core_attach_frac': CORE_ATTACH_FRAC,
                }
                rho_cp = save_one(out_dir, edges, u_lab, v_lab, K, params, is_core_v)
                print(f"K={K} edges={len(edges)} rho={rho_cp:.3f}")

                manifest_rows.append({
                    'folder': folder, 'mu': mu, 'trial': trial, 'seed': seed,
                    'n_u': N_U, 'n_v': N_V + n_core_v, 'n_core_v': n_core_v,
                    'rho_cp': rho_cp,
                    'n_edges': len(edges), 'K_true': K,
                })

    manifest = pd.DataFrame(manifest_rows).sort_values(
        ['mu', 'n_core_v', 'trial']).reset_index(drop=True)
    manifest.to_csv(os.path.join(OUTPUT_ROOT, 'manifest.csv'), index=False)

    print()
    print("=" * 70)
    print(f"DONE - {len(manifest)} bipartite graphs in {OUTPUT_ROOT}")
    print(f"Manifest: {OUTPUT_ROOT / 'manifest.csv'}")
    print("=" * 70)


if __name__ == '__main__':
    _run_main_sweep()
