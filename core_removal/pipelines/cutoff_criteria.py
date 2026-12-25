import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

REAL = ROOT / 'core_removal/output/cutoff'
SYN = ROOT / 'synthetic/output/cutoff'
DATASETS = ['lego', 'newsgroups', 'mtg', 'recipes', 'coauthorship', 'protein',
            'corporate']
CRITERIA = ['fixed_5', 'fixed_10', 'absQ_max', 'absQ_first_peak', 'rawQ_max',
            'lcc_0.95', 'lcc_0.90', 'ncomm_1.5x', 'conc_knee']


def _argmax_first(c, col):
    v = c[col].to_numpy()
    return float(c.pct_removed.to_numpy()[int(np.argmax(v))])


def _first_peak(c, col):
    """pct_removed at which col first stops increasing (last level if it never does)."""
    p, v = c.pct_removed.to_numpy(), c[col].to_numpy()
    for i in range(len(v) - 1):
        if v[i + 1] <= v[i]:
            return float(p[i])
    return float(p[-1])


def _largest_with(c, mask):
    """Largest pct_removed where mask holds (0 if none)."""
    ok = c.pct_removed.to_numpy()[np.asarray(mask)]
    return float(ok.max()) if len(ok) else 0.0


def snap_down(value, grid):
    """Largest grid value <= value (grid minimum if none)."""
    g = np.asarray(sorted(grid))
    ok = g[g <= value + 1e-9]
    return float(ok.max()) if len(ok) else float(g.min())


def picks(c, conc_knee_pct=None):
    """Map each cut-off criterion to the pct_removed it selects on sweep curve c."""
    c = c.sort_values('pct_removed').reset_index(drop=True)
    grid = c.pct_removed.tolist()
    base_nc = float(c.loc[c.pct_removed == 0, 'n_comm'].iloc[0])
    out = {
        'fixed_5': 5.0 if 5.0 in grid else snap_down(5.0, grid),
        'fixed_10': 10.0 if 10.0 in grid else snap_down(10.0, grid),
        'absQ_max': _argmax_first(c, 'abs_Q'),
        'absQ_first_peak': _first_peak(c, 'abs_Q'),
        'rawQ_max': _argmax_first(c, 'Q_B'),
        'lcc_0.95': _largest_with(c, c.lcc_frac >= 0.95),
        'lcc_0.90': _largest_with(c, c.lcc_frac >= 0.90),
        'ncomm_1.5x': _largest_with(c, c.n_comm <= 1.5 * base_nc),
    }
    if conc_knee_pct is not None:
        out['conc_knee'] = snap_down(conc_knee_pct, grid)
    return out


def score(c, pick):
    """ARI at pick vs. the best level (oracle) and vs. no removal (dARI_pick)."""
    c = c.sort_values('pct_removed')
    ari = dict(zip(c.pct_removed, c.ARI))
    oracle = max(ari, key=ari.get)
    return {'pick': pick, 'ARI_pick': ari[pick], 'oracle_pct': oracle,
            'ARI_oracle': ari[oracle], 'regret': ari[oracle] - ari[pick],
            'dARI_pick': ari[pick] - ari[0.0]}


def conc_knee_from_degrees(deg_values):
    """Percentage of items with degree above the mean degree."""
    k = np.asarray(sorted(deg_values, reverse=True), dtype=float)
    return 100.0 * float((k > k.mean()).sum()) / len(k)


def real_degree_knees():
    from core_removal.pipelines.characterize_core import load
    from core_removal.pipelines.rewiring_lib import degrees
    out = {}
    for ds in DATASETS:
        if not (REAL / f'{ds}.csv').exists():
            continue
        data, _ = load(ds, exclude_nonbuilding=(ds == 'lego'))
        _, deg_part = degrees(data['incidence'])
        out[ds] = conc_knee_from_degrees(list(deg_part.values()))
    return out


def real():
    """Score every criterion on the real-network degree sweeps; write criteria_real.csv and a summary."""
    knees = real_degree_knees()
    rows, curves = [], {}
    for ds in DATASETS:
        f = REAL / f'{ds}.csv'
        if not f.exists():
            print(f'  (no sweep yet for {ds})')
            continue
        d = pd.read_csv(f)
        c = d[d.ranker.isin(['baseline', 'degree'])].sort_values('pct_removed')
        curves[ds] = c
        pk = picks(c, knees[ds])
        for crit, p in pk.items():
            rows.append({'dataset': ds, 'ranker': 'degree', 'criterion': crit,
                         **score(c, p), 'conc_knee_raw_pct': knees[ds],
                         'n_seeds': int(c.n_seeds.iloc[0]),
                         'n_config': int(c.n_config.iloc[0]),
                         'grid_max': float(c.pct_removed.max())})
    R = pd.DataFrame(rows)
    R.to_csv(REAL / 'criteria_real.csv', index=False)

    lines = ['Cut-off criteria on the real networks (degree ranker, barber_lv, '
             'seeds 42..46, 5 config-model reps; LEGO filtered).', '']
    for ds, c in curves.items():
        lines.append(f'== {ds}  (grid 0..{c.pct_removed.max():g}%, '
                     f'ARI-oracle {c.loc[c.ARI.idxmax(), "pct_removed"]:g}% '
                     f'= {c.ARI.max():.3f}, baseline {c.ARI.iloc[0]:.3f}; '
                     f'mean-degree knee {knees[ds]:.1f}%)')
        lines.append('   pct    ARI   n_comm  lcc    Q_B   Q_cfg  absQ')
        for _, r in c.iterrows():
            lines.append(f'  {r.pct_removed:5g}  {r.ARI:.3f}  {r.n_comm:6.0f}  '
                         f'{r.lcc_frac:.3f}  {r.Q_B:.3f}  {r.Q_config:.3f}  {r.abs_Q:+.3f}')
        sub = R[R.dataset == ds].set_index('criterion')
        lines.append('  criterion        pick   ARI(pick)  regret  dARI')
        for crit in CRITERIA:
            if crit in sub.index:
                r = sub.loc[crit]
                lines.append(f'  {crit:<15s} {r.pick:5g}   {r.ARI_pick:.3f}     '
                             f'{r.regret:.3f}  {r.dARI_pick:+.3f}')
        lines.append('')
    lines.append('Summary over datasets (regret = ARI(oracle) - ARI(pick)):')
    lines.append('  criterion        median  mean   max    #harm (dARI<0)  #exact')
    for crit in CRITERIA:
        s = R[R.criterion == crit]
        if len(s) == 0:
            continue
        lines.append(f'  {crit:<15s}  {s.regret.median():.3f}  {s.regret.mean():.3f}  '
                     f'{s.regret.max():.3f}  {int((s.dARI_pick < -1e-9).sum()):>3d}/{len(s)}'
                     f'           {int((s.pick == s.oracle_pct).sum())}/{len(s)}')
    (REAL / 'criteria_real_summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def lego_rankers():
    f = REAL / 'lego.csv'
    if not f.exists():
        return
    d = pd.concat([pd.read_csv(f)] + [pd.read_csv(g) for g in sorted(REAL.glob('lego__*.csv'))],
                  ignore_index=True).drop_duplicates(['ranker', 'pct_removed'])
    base = d[d.ranker == 'baseline']
    rows = []
    for rk in sorted(set(d.ranker) - {'baseline'}):
        c = pd.concat([base, d[d.ranker == rk]]).sort_values('pct_removed')
        for crit, p in picks(c).items():
            rows.append({'dataset': 'lego', 'ranker': rk, 'criterion': crit,
                         **score(c, p)})
    L = pd.DataFrame(rows)
    L.to_csv(REAL / 'criteria_lego_rankers.csv', index=False)
    print('\nLEGO per ranker (pick / oracle / regret):')
    for crit in ['fixed_5', 'absQ_max', 'absQ_first_peak']:
        s = L[L.criterion == crit]
        print(f'  {crit:<15s} ' + '  '.join(
            f'{r.ranker}: {r.pick:g}/{r.oracle_pct:g}/{r.regret:.3f}'
            for _, r in s.iterrows()))


def synthetic(curves='synthetic_curves.csv', tag='', core_kind='bridge core'):
    """Score every criterion on each synthetic sweep and compare picks with the planted core size."""
    f = SYN / curves
    if not f.exists():
        print(f'  (no synthetic curves yet: {f.name})')
        return
    d = pd.read_csv(f)
    keys = ['core_frac_planted', 'bundle_size', 'overlap', 'rep']
    rows = []
    for k, c in d.groupby(keys):
        c = c.sort_values('pct_removed')
        pk = picks(c)
        for crit, p in pk.items():
            rows.append({**dict(zip(keys, k)), 'criterion': crit, **score(c, p),
                         'planted_pct': 100.0 * k[0],
                         'baseline_ARI': float(c.ARI.iloc[0]),
                         'core_exhausted_pct': float(
                             c.loc[c.core_removed_frac >= 1.0 - 1e-9, 'pct_removed'].min())})
    S = pd.DataFrame(rows)
    S.to_csv(SYN / f'criteria_synthetic{tag}.csv', index=False)

    lines = [f'Cut-off criteria on {S.groupby(keys).ngroups} synthetic sweeps '
             f'(affiliation_core, {core_kind}, degree ranker, 2 seeds, 5 config reps).',
             '']
    oracle = S[S.criterion == 'absQ_max']
    lines.append('ARI-optimal fraction vs planted core size:')
    for cf, s in oracle.groupby('core_frac_planted'):
        lines.append(f'  planted {100*cf:>4g}%  oracle median {s.oracle_pct.median():>4g}%  '
                     f'(IQR {s.oracle_pct.quantile(.25):g}-{s.oracle_pct.quantile(.75):g}), '
                     f'core exhausted at {s.core_exhausted_pct.median():g}%')
    lines.append('')
    lines.append('criterion        median_regret  mean_regret  #harm  median|pick-planted|  '
                 'median|pick-oracle|')
    for crit in CRITERIA:
        s = S[S.criterion == crit]
        if len(s) == 0:
            continue
        lines.append(f'{crit:<15s}  {s.regret.median():.3f}          {s.regret.mean():.3f}       '
                     f'{int((s.dARI_pick < -1e-9).sum()):>3d}/{len(s)}  '
                     f'{(s.pick - s.planted_pct).abs().median():>5.1f}                '
                     f'{(s.pick - s.oracle_pct).abs().median():>5.1f}')
    lines.append('')
    lines.append('absQ_max pick by planted core size (median, IQR) and regret:')
    for cf, s in S[S.criterion == 'absQ_max'].groupby('core_frac_planted'):
        lines.append(f'  planted {100*cf:>4g}%  pick {s.pick.median():>4g}% '
                     f'({s.pick.quantile(.25):g}-{s.pick.quantile(.75):g})  '
                     f'regret median {s.regret.median():.3f} mean {s.regret.mean():.3f}')
    lines.append('fixed_5 regret by planted core size:')
    for cf, s in S[S.criterion == 'fixed_5'].groupby('core_frac_planted'):
        lines.append(f'  planted {100*cf:>4g}%  regret median {s.regret.median():.3f} '
                     f'mean {s.regret.mean():.3f}  #harm {int((s.dARI_pick < -1e-9).sum())}/{len(s)}')
    (SYN / f'criteria_synthetic{tag}_summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def mtg_labels():
    """Compare criterion picks on MTG under its two labels (set vs. color)."""
    files = {'set': REAL / 'mtg.csv', 'color': REAL / 'mtg_color.csv'}
    if not all(f.exists() for f in files.values()):
        print('  (mtg_color.csv missing; skip)')
        return
    rows = []
    for lab, f in files.items():
        d = pd.read_csv(f)
        c = d[d.ranker.isin(['baseline', 'degree'])].sort_values('pct_removed')
        for crit, pk in picks(c).items():
            rows.append({'label': lab, 'criterion': crit, **score(c, pk),
                         'baseline_ARI': float(c.ARI.iloc[0]),
                         'absQ_baseline': float(c.abs_Q.iloc[0]),
                         'absQ_max_value': float(c.abs_Q.max())})
    S = pd.DataFrame(rows)
    S.to_csv(REAL / 'criteria_mtg_labels.csv', index=False)
    lines = ['MTG (decks x cards, degree ranker, 5 seeds, 5 config reps) under both labels', '']
    for crit in ('absQ_max', 'fixed_5', 'fixed_10'):
        for lab in ('set', 'color'):
            r = S[(S.label == lab) & (S.criterion == crit)].iloc[0]
            lines.append(f'  {crit:<9s} label={lab:<6s} pick {r.pick:>4g}%  ARI(pick) {r.ARI_pick:.3f}  '
                         f'baseline {r.baseline_ARI:.3f}  dARI {r.dARI_pick:+.3f}  '
                         f'oracle {r.oracle_pct:g}% ({r.ARI_oracle:.3f})  regret {r.regret:.3f}')
    txt = '\n'.join(lines) + '\n'
    (REAL / 'criteria_mtg_labels_summary.txt').write_text(txt)
    print(txt)


def _decision_block(S, name, crit='absQ_max'):
    """Confusion table of 'criterion removes (pick > 0)' vs 'removal helps (oracle gain > EPS)'.
    Returns (report lines, annotated rows)."""
    EPS = 0.01
    s = S[S.criterion == crit].copy()
    s['helps'] = (s.ARI_oracle - s.baseline_ARI) > EPS
    s['removes'] = s.pick > 0
    tp = int((s.helps & s.removes).sum()); fn = int((s.helps & ~s.removes).sum())
    fp = int((~s.helps & s.removes).sum()); tn = int((~s.helps & ~s.removes).sum())
    harm = s[s.removes & (s.dARI_pick < -1e-9)]
    out = [f'{name}: n={len(s)}, criterion={crit}, "helps" = oracle ARI - baseline > {EPS}',
           f'                     criterion removes   criterion refuses (pick 0)',
           f'  removal helps        {tp:>5d}               {fn:>5d}',
           f'  removal does not     {fp:>5d}               {tn:>5d}',
           f'  accuracy {(tp+tn)/max(1,len(s)):.3f}; removes-but-harms (dARI<0 at pick): '
           f'{len(harm)}/{int(s.removes.sum())} removals, '
           f'worst dARI {harm.dARI_pick.min() if len(harm) else 0:+.3f}',
           f'  mean dARI at pick {s.dARI_pick.mean():+.3f}; '
           f'mean oracle benefit {(s.ARI_oracle - s.baseline_ARI).mean():+.3f}']
    return out, s


def synthetic_sign_decision():
    parts, pooled = [], []
    for curves, tag, kind in [('synthetic_curves.csv', '', 'bridge core (p_bridge=1)'),
                              ('synthetic_curves_hub.csv', '_hub', 'hub core (p_bridge=0)')]:
        f = SYN / f'criteria_synthetic{tag}.csv'
        if not f.exists():
            parts.append(f'  (missing {f.name})'); continue
        S = pd.read_csv(f)
        for crit in ('absQ_max', 'fixed_5'):
            blk, s = _decision_block(S, f'synthetic {kind}', crit)
            parts += blk + ['']
            if crit == 'absQ_max':
                pooled.append(s)
    if len(pooled) == 2:
        blk, _ = _decision_block(pd.concat(pooled).assign(criterion='absQ_max'),
                                 'synthetic POOLED bridge + hub')
        parts += blk + ['']
    fr = REAL / 'criteria_real.csv'
    if fr.exists():
        R = pd.read_csv(fr)
        if 'baseline_ARI' not in R.columns:
            R['baseline_ARI'] = R.ARI_pick - R.dARI_pick
        for crit in ('absQ_max', 'fixed_5'):
            blk, s = _decision_block(R, 'real networks (degree ranker, 7 datasets)', crit)
            parts += blk
            parts += ['  per dataset: ' + ', '.join(
                f'{r.dataset} pick {r.pick:g}% (oracle {r.oracle_pct:g}%, '
                f'benefit {r.ARI_oracle - r.baseline_ARI:+.3f}, dARI {r.dARI_pick:+.3f})'
                for r in s.itertuples()), '']
    txt = '\n'.join(parts) + '\n'
    (SYN / 'sign_decision_summary.txt').write_text(txt)
    print(txt)


if __name__ == '__main__':
    real()
    lego_rankers()
    synthetic()
    synthetic(curves='synthetic_curves_hub.csv', tag='_hub', core_kind='hub core')
    synthetic_sign_decision()
    mtg_labels()
