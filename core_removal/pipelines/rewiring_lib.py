import numpy as np


def degrees(incidence):
    deg_set, deg_part = {}, {}
    for s, parts in incidence.items():
        deg_set[s] = len(parts)
        for p in parts:
            deg_part[p] = deg_part.get(p, 0) + 1
    return deg_set, deg_part


def core_parts_by_degree(incidence, top_frac=0.01, deg_part=None):
    if deg_part is None:
        _, deg_part = degrees(incidence)
    parts_sorted = sorted(deg_part, key=lambda p: deg_part[p], reverse=True)
    k = max(1, int(round(top_frac * len(parts_sorted))))
    return parts_sorted[:k]


def degree_assortativity(incidence, deg_set=None, deg_part=None):
    """Pearson and Spearman correlation of set degree vs part degree across edges."""
    if deg_set is None or deg_part is None:
        deg_set, deg_part = degrees(incidence)
    xs = np.fromiter((deg_set[s] for s, parts in incidence.items() for _ in parts),
                     dtype=np.float64)
    ys = np.fromiter((deg_part[p] for parts in incidence.values() for p in parts),
                     dtype=np.float64)
    if xs.size < 2 or xs.std() == 0 or ys.std() == 0:
        return float('nan'), float('nan')
    pearson = float(np.corrcoef(xs, ys)[0, 1])
    from scipy.stats import spearmanr
    spearman = float(spearmanr(xs, ys).statistic)
    return pearson, spearman


def edge_concentration(incidence, top_frac=0.01, deg_part=None):
    """Fraction of all edges attached to the top top_frac parts by degree."""
    if deg_part is None:
        _, deg_part = degrees(incidence)
    degs = np.array(sorted(deg_part.values(), reverse=True), dtype=np.float64)
    total = degs.sum()
    k = max(1, int(round(top_frac * len(degs))))
    return float(degs[:k].sum() / total) if total > 0 else float('nan')


def part_participation(incidence, set_list, labels, parts, deg_part=None):
    """Per part: (1 - sum of squared label fractions over its labelled sets, n labelled sets)."""
    lab = {s: int(l) for s, l in zip(set_list, labels)}
    want = set(parts)
    nbrs = {p: [] for p in want}
    for s, ps in incidence.items():
        sl = lab.get(s, -1)
        if sl < 0:
            continue
        for p in ps:
            if p in want:
                nbrs[p].append(sl)
    out = {}
    for p in parts:
        cl = nbrs[p]
        k = len(cl)
        if k == 0:
            out[p] = (float('nan'), 0)
            continue
        _, counts = np.unique(np.asarray(cl), return_counts=True)
        frac = counts / k
        out[p] = (float(1.0 - np.sum(frac ** 2)), k)
    return out


def core_participation(incidence, set_list, labels, top_frac=0.01,
                       deg_part=None, weighted=True):
    """Mean participation of the top top_frac parts by degree, weighted by labelled degree; return (value, n parts)."""
    if deg_part is None:
        _, deg_part = degrees(incidence)
    core = core_parts_by_degree(incidence, top_frac, deg_part)
    pp = part_participation(incidence, set_list, labels, core, deg_part)
    vals, wts = [], []
    for p in core:
        part, keff = pp[p]
        if np.isnan(part) or keff == 0:
            continue
        vals.append(part)
        wts.append(keff if weighted else 1.0)
    if not vals:
        return float('nan'), 0
    vals = np.asarray(vals); wts = np.asarray(wts, dtype=np.float64)
    return float(np.average(vals, weights=wts)), len(vals)


def rewire_biased(incidence, rng, mode='random', bias=1.0,
                  snapshot_fracs=(0.25, 0.5, 1.0, 2.0, 3.0, 5.0),
                  attempt_mult=40, deg_set=None, deg_part=None):
    """Degree-preserving edge swaps, with probability bias restricted to (dis)assortative swaps.
    Yields (swaps per edge, incidence snapshot) at each snapshot_fracs level.
    """
    if deg_set is None or deg_part is None:
        deg_set, deg_part = degrees(incidence)
    ds, dp = deg_set, deg_part

    edges = [(s, p) for s, parts in incidence.items() for p in parts]
    m = len(edges)
    edge_set = set(edges)
    base_keys = list(incidence.keys())

    targets = sorted({int(round(f * m)) for f in snapshot_fracs})
    cap = int(attempt_mult * max(snapshot_fracs) * m)

    def make_inc():
        inc = {s: set() for s in base_keys}
        for s, p in edge_set:
            inc[s].add(p)
        return inc

    swapped = 0
    attempts = 0
    for tgt in targets:
        while swapped < tgt and attempts < cap:
            attempts += 1
            i = int(rng.integers(0, m))
            j = int(rng.integers(0, m))
            if i == j:
                continue
            a, b = edges[i]
            c, d = edges[j]
            if a == c or b == d:
                continue
            if (a, d) in edge_set or (c, b) in edge_set:
                continue
            if mode == 'random':
                do = True
            else:
                delta = (ds[a] - ds[c]) * (dp[d] - dp[b])
                if rng.random() < bias:
                    do = (delta > 0) if mode == 'assortative' else (delta < 0)
                else:
                    do = rng.random() < 0.5
            if not do:
                continue
            edge_set.discard((a, b)); edge_set.discard((c, d))
            edge_set.add((a, d)); edge_set.add((c, b))
            edges[i] = (a, d); edges[j] = (c, b)
            swapped += 1
        yield swapped / m, make_inc()


def rewire_disperse(incidence, set_list, labels, rng, core_parts,
                    snapshot_fracs=(0.1, 0.25, 0.5, 0.75, 1.0),
                    attempt_mult=60, deg_part=None):
    """Degree-preserving swaps moving core parts out of their majority-label sets into sets of other labels.
    Yields (swaps / core edges, incidence snapshot) at each snapshot_fracs level.
    """
    if deg_part is None:
        _, deg_part = degrees(incidence)
    lab = {s: int(l) for s, l in zip(set_list, labels)}
    core = set(core_parts)

    set_parts = {s: set(ps) for s, ps in incidence.items()}
    part_sets = {}
    for s, ps in set_parts.items():
        for p in ps:
            part_sets.setdefault(p, set()).add(s)

    sets_by_label = {}
    for s in set_list:
        if lab[s] >= 0:
            sets_by_label.setdefault(lab[s], []).append(s)
    all_labels = sorted(sets_by_label)
    if len(all_labels) < 2:
        yield from ((0.0, {s: set(ps) for s, ps in set_parts.items()})
                    for _ in snapshot_fracs)
        return

    FAIL_LIMIT = 25

    home, athome = {}, {}
    for p in core:
        ss = part_sets.get(p, set())
        cnt = {}
        for s in ss:
            ls = lab[s]
            if ls >= 0:
                cnt[ls] = cnt.get(ls, 0) + 1
        if not cnt:
            continue
        h = max(cnt, key=cnt.get)
        home[p] = h
        athome[p] = {s for s in ss if lab[s] == h}
    active = [p for p in core if athome.get(p)]
    fail = {p: 0 for p in active}
    n_core_edges = sum(deg_part[p] for p in core if p in home)

    targets = sorted({int(round(f * n_core_edges)) for f in snapshot_fracs})
    cap = int(attempt_mult * max(snapshot_fracs) * max(1, n_core_edges))

    def make_inc():
        return {s: set(ps) for s, ps in set_parts.items()}

    def drop(idx):
        active[idx] = active[-1]
        active.pop()

    swapped = 0
    attempts = 0
    for tgt in targets:
        while swapped < tgt and attempts < cap and active:
            attempts += 1
            idx = int(rng.integers(0, len(active)))
            p = active[idx]
            ah = athome[p]
            if not ah:
                drop(idx)
                continue
            s_home = next(iter(ah))
            l2 = all_labels[int(rng.integers(0, len(all_labels)))]
            if l2 == home[p]:
                continue
            c = sets_by_label[l2]
            s_away = c[int(rng.integers(0, len(c)))]
            ps_away = set_parts[s_away]
            ok = (p not in ps_away and bool(ps_away))
            q = None
            if ok:
                q = next(iter(ps_away)) if len(ps_away) == 1 else \
                    list(ps_away)[int(rng.integers(0, len(ps_away)))]
                if q == p or q in core or q in set_parts[s_home]:
                    ok = False
            if not ok:
                fail[p] += 1
                if fail[p] >= FAIL_LIMIT:
                    drop(idx)
                continue
            set_parts[s_home].discard(p); set_parts[s_home].add(q)
            set_parts[s_away].discard(q); set_parts[s_away].add(p)
            part_sets[p].discard(s_home); part_sets[p].add(s_away)
            part_sets[q].discard(s_away); part_sets[q].add(s_home)
            ah.discard(s_home)
            fail[p] = 0
            swapped += 1
            if not ah:
                drop(idx)
        yield swapped / max(1, n_core_edges), make_inc()


def rewire_concentrate(incidence, set_list, labels, rng, core_parts,
                       snapshot_fracs=(0.1, 0.25, 0.5, 1.0, 2.0),
                       attempt_mult=60, deg_part=None):
    """Degree-preserving swaps moving core parts into sets of their majority label (more labels if stuck).
    Yields (swaps / core edges, incidence snapshot) at each snapshot_fracs level.
    """
    if deg_part is None:
        _, deg_part = degrees(incidence)
    lab = {s: int(l) for s, l in zip(set_list, labels)}
    core = set(core_parts)

    set_parts = {s: set(ps) for s, ps in incidence.items()}
    part_sets = {}
    for s, ps in set_parts.items():
        for p in ps:
            part_sets.setdefault(p, set()).add(s)

    sets_by_label = {}
    for s in set_list:
        sets_by_label.setdefault(lab[s], []).append(s)

    n_comm = len({v for v in lab.values() if v >= 0})
    max_targets = max(2, int(round(0.20 * max(1, n_comm))))
    FAIL_LIMIT = 25

    target, away, cand = {}, {}, {}
    for p in core:
        ss = part_sets.get(p, set())
        if not ss:
            continue
        cnt = {}
        for s in ss:
            ls = lab[s]
            if ls >= 0:
                cnt[ls] = cnt.get(ls, 0) + 1
        if not cnt:
            continue
        h = max(cnt, key=cnt.get)
        target[p] = {h}
        away[p] = {s for s in ss if lab[s] not in target[p]}
        cand[p] = list(sets_by_label.get(h, ()))
    active = [p for p in core if away.get(p)]
    fail = {p: 0 for p in active}
    n_core_edges = sum(deg_part[p] for p in core if p in target)

    def expand_target(p):
        cnt = {}
        for s in away[p]:
            ls = lab[s]
            if ls >= 0 and ls not in target[p]:
                cnt[ls] = cnt.get(ls, 0) + 1
        if not cnt:
            return False
        h2 = max(cnt, key=cnt.get)
        target[p].add(h2)
        away[p] = {s for s in away[p] if lab[s] not in target[p]}
        cand[p].extend(sets_by_label.get(h2, ()))
        return True

    targets = sorted({int(round(f * n_core_edges)) for f in snapshot_fracs})
    cap = int(attempt_mult * max(snapshot_fracs) * max(1, n_core_edges))

    def make_inc():
        return {s: set(ps) for s, ps in set_parts.items()}

    def drop(idx):
        active[idx] = active[-1]
        active.pop()

    swapped = 0
    attempts = 0
    for tgt in targets:
        while swapped < tgt and attempts < cap and active:
            attempts += 1
            idx = int(rng.integers(0, len(active)))
            p = active[idx]
            aw = away[p]
            if not aw:
                drop(idx)
                continue
            s_out = next(iter(aw))
            c = cand[p]
            s_in = c[int(rng.integers(0, len(c)))]
            ps_in = set_parts[s_in]
            ok = (s_in != s_out and p not in ps_in and bool(ps_in))
            q = None
            if ok:
                q = next(iter(ps_in)) if len(ps_in) == 1 else \
                    list(ps_in)[int(rng.integers(0, len(ps_in)))]
                if q == p or q in core or q in set_parts[s_out]:
                    ok = False
            if not ok:
                fail[p] += 1
                if fail[p] >= FAIL_LIMIT:
                    if len(target[p]) < max_targets and expand_target(p):
                        fail[p] = 0
                    else:
                        drop(idx)
                continue
            set_parts[s_out].discard(p); set_parts[s_out].add(q)
            set_parts[s_in].discard(q); set_parts[s_in].add(p)
            part_sets[p].discard(s_out); part_sets[p].add(s_in)
            part_sets[q].discard(s_in); part_sets[q].add(s_out)
            aw.discard(s_out)
            fail[p] = 0
            swapped += 1
            if not aw:
                drop(idx)
        yield swapped / max(1, n_core_edges), make_inc()
