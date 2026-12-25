from __future__ import annotations

import numpy as np


def generate(
    n_containers: int = 600,
    n_communities: int = 8,
    n_specific_per_comm: int = 60,
    bundle_size: float = 25.0,
    pi_core: float = 0.35,
    p_bridge: float = 1.0,
    overlap: float = 0.55,
    broadness: float = 0.25,
    core_size: int | None = None,
    alpha0: float = 1.0,
    community_size_dist: str = 'uniform',
    label_noise: float = 0.0,
    fixed_bundle: bool = False,
    seed: int = 0,
):
    """Generate a bipartite graph where containers draw items from community pools plus a shared core.
    Returns dict with incidence (container -> item set), set_list, part_list, labels, is_core, meta."""
    rng = np.random.default_rng(seed)
    K = int(n_communities)
    N = int(n_containers)
    nspc = int(n_specific_per_comm)
    M_spec = K * nspc
    if core_size is None:
        core_size = max(1, int(round(0.05 * M_spec / 0.95)))
    core_size = int(core_size)
    core_ids = np.arange(M_spec, M_spec + core_size)
    M_total = M_spec + core_size
    part_list = list(range(M_total))

    if community_size_dist == 'powerlaw':
        props = (np.arange(1, K + 1, dtype=float)) ** (-1.0)
    else:
        props = np.ones(K, dtype=float)
    props = props / props.sum()

    core_home = np.arange(core_size) % K
    uniform_row = np.full(K, 1.0 / K)
    core_psi = np.empty((core_size, K), dtype=float)
    for c in range(core_size):
        onehot = np.zeros(K); onehot[core_home[c]] = 1.0
        core_psi[c] = (1.0 - p_bridge) * onehot + p_bridge * uniform_row
    core_w = np.ones(core_size, dtype=float)

    z = rng.choice(K, size=N, p=props)

    incidence: dict[int, set] = {}
    for d in range(N):
        zi = int(z[d])
        p_d = rng.dirichlet(np.full(K, alpha0))
        onehot = np.zeros(K); onehot[zi] = 1.0
        theta = (1.0 - overlap) * onehot + overlap * p_d

        L = int(round(bundle_size)) if fixed_bundle else int(rng.poisson(bundle_size))
        L = max(1, L)

        is_core_slot = rng.random(L) < pi_core
        n_core = int(is_core_slot.sum())
        n_spec = L - n_core

        bundle: set = set()

        if n_core and core_size > 0:
            w = core_w * core_psi[:, zi]
            sw = w.sum()
            if sw > 0:
                picks = rng.choice(core_ids, size=n_core, p=w / sw)
                bundle.update(int(x) for x in picks)
            else:
                n_spec += n_core

        if n_spec:
            comms = rng.choice(K, size=n_spec, p=theta)
            broad = rng.random(n_spec) < broadness
            within = comms * nspc + rng.integers(0, nspc, size=n_spec)
            anyv = rng.integers(0, M_spec, size=n_spec)
            vs = np.where(broad, anyv, within)
            bundle.update(int(x) for x in vs)

        incidence[d] = bundle

    labels = z.astype(int).copy()
    if label_noise > 0:
        n_flip = int(round(label_noise * N))
        if n_flip > 0:
            idx = rng.choice(N, size=n_flip, replace=False)
            labels[idx] = rng.integers(0, K, size=n_flip)

    is_core = {int(p): (p >= M_spec) for p in part_list}

    meta = dict(
        n_containers=N, n_communities=K, n_specific_per_comm=nspc,
        bundle_size=bundle_size, pi_core=pi_core, p_bridge=p_bridge,
        overlap=overlap, broadness=broadness, core_size=core_size,
        alpha0=alpha0, community_size_dist=community_size_dist,
        label_noise=label_noise, fixed_bundle=fixed_bundle, seed=seed,
        M_spec=M_spec, M_total=M_total,
        n_edges=int(sum(len(v) for v in incidence.values())),
    )
    return dict(incidence=incidence, set_list=list(range(N)), part_list=part_list,
                labels=labels, is_core=is_core, meta=meta)


def measure_axes(g):
    """Measure edge concentration on top-degree items, normalized core participation and median bundle size."""
    from core_removal.pipelines.rewiring_lib import (
        degrees, edge_concentration, core_participation)
    inc, set_list, labels = g['incidence'], g['set_list'], g['labels']
    K = g['meta']['n_communities']
    _, deg_part = degrees(inc)
    conc1 = edge_concentration(inc, 0.01, deg_part)
    conc5 = edge_concentration(inc, 0.05, deg_part)
    part_w, ncore = core_participation(inc, set_list, labels, 0.05, deg_part)
    ceil = 1.0 - 1.0 / max(2, K)
    bundle_med = float(np.median([len(inc[s]) for s in set_list]))
    return dict(concentration=float(conc5), concentration_top1=float(conc1),
                participation_norm=float(part_w / ceil) if ceil else float('nan'),
                bundle_median=bundle_med, n_core_top5pct=int(ncore))


def baseline_ari(g, seeds=(42, 43), detector='barber_lv'):
    """Return (mean ARI, mean number of communities) over detector seeds on the full graph."""
    from core_removal.pipelines.core_removal_nmi import (
        build_graph, evaluate_cell, DETECTORS)
    inc, set_list, part_list, labels = (
        g['incidence'], g['set_list'], g['part_list'], np.asarray(g['labels']))
    det = DETECTORS[detector]
    G = build_graph(set_list, part_list, inc)
    aris, ncs = [], []
    for s in seeds:
        _, _, ari, nc = evaluate_cell(
            G, set_list, labels, (lambda gg, ss=s: det(gg, seed=ss)))
        aris.append(ari); ncs.append(nc)
    return float(np.mean(aris)), float(np.mean(ncs))


def removal_benefit(g, pcts=(1, 2, 5, 10), seeds=(42, 43), detector='barber_lv',
                    fixed_pct=5):
    """Remove the top pct% highest-degree items and compare ARI to the unremoved baseline.
    per_pct maps pct -> (ARI, n_communities); benefit_oracle uses the best pct."""
    from core_removal.pipelines.core_removal_nmi import (
        build_graph, evaluate_cell, DETECTORS)
    from core_removal.pipelines.rewiring_lib import degrees
    inc, set_list, part_list, labels = (
        g['incidence'], g['set_list'], g['part_list'], np.asarray(g['labels']))
    det = DETECTORS[detector]
    _, deg_part = degrees(inc)
    ranked = sorted(deg_part, key=lambda p: deg_part[p], reverse=True)
    M = len(part_list)

    def eval_keep(keep):
        G = build_graph(set_list, keep, inc)
        aris, ncs = [], []
        for s in seeds:
            _, _, ari, nc = evaluate_cell(
                G, set_list, labels, (lambda gg, ss=s: det(gg, seed=ss)))
            aris.append(ari); ncs.append(nc)
        return float(np.mean(aris)), float(np.mean(ncs))

    pcts = tuple(sorted(set(pcts) | {fixed_pct}))
    base_ari, base_nc = eval_keep(part_list)
    per = {}
    for pct in pcts:
        k = int(round(pct / 100.0 * M))
        keep = [p for p in part_list if p not in set(ranked[:k])] if k else list(part_list)
        per[pct] = eval_keep(keep)
    best_pct = max(pcts, key=lambda p: per[p][0])
    best_ari, best_nc = per[best_pct]
    fixed_ari, fixed_nc = per[fixed_pct]
    return dict(baseline_ari=base_ari, baseline_ncomm=base_nc,
                fixed_pct=fixed_pct, fixed_ari=fixed_ari, fixed_ncomm=fixed_nc,
                benefit_fixed=fixed_ari - base_ari,
                best_pct=best_pct, best_ari=best_ari, best_ncomm=best_nc,
                benefit_oracle=best_ari - base_ari, per_pct=per)


REGIMES = {
    'lego':    dict(n_specific_per_comm=60, bundle_size=35, pi_core=0.72,
                    p_bridge=1.0, overlap=0.45, broadness=0.15),
    'hub':     dict(n_specific_per_comm=40, bundle_size=25, pi_core=0.55,
                    p_bridge=0.0, overlap=0.55, broadness=0.25, core_size=8),
    'recipes': dict(n_specific_per_comm=40, bundle_size=9, pi_core=0.45,
                    p_bridge=0.80, overlap=0.30, broadness=0.15),
    'no_core': dict(n_specific_per_comm=60, bundle_size=35, pi_core=0.03,
                    p_bridge=1.0, overlap=0.45, broadness=0.15),
}


def _smoke():
    print(f"{'regime':<9} {'conc5':>5} {'part':>5} {'bund':>5} "
          f"{'baseARI':>7} {'ari@5':>7} {'ben@5':>7} {'benOra':>7} "
          f"{'nc(base->5)':>13}")
    for name, kw in REGIMES.items():
        g = generate(seed=1, **kw)
        ax = measure_axes(g)
        rb = removal_benefit(g)
        print(f"{name:<9} {ax['concentration']:>5.2f} {ax['participation_norm']:>5.2f} "
              f"{ax['bundle_median']:>5.0f} {rb['baseline_ari']:>7.3f} "
              f"{rb['fixed_ari']:>7.3f} {rb['benefit_fixed']:>+7.3f} "
              f"{rb['benefit_oracle']:>+7.3f} "
              f"{rb['baseline_ncomm']:>6.0f}->{rb['fixed_ncomm']:<6.0f}")


if __name__ == '__main__':
    _smoke()
