import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from core_removal.pipelines.cutoff_criteria import picks, score

CUT = ROOT / 'core_removal/output/cutoff'
H = ROOT / 'core_removal/output/heldout'
NETWORKS = ['movielens', 'pollinators', 'sider', 'airports', 'debian']
NAMES = {'movielens': 'MovieLens-1M', 'pollinators': 'pollinators', 'sider': 'SIDER',
         'airports': 'airports', 'debian': 'Debian'}
EPS = 0.01


def predictions():
    """Parse per-network gate values and the predicted effect from preregistration.txt."""
    txt = (H / 'preregistration.txt').read_text()
    out = {}
    for block in re.split(r'={10,} ', txt)[1:]:
        name = block.split('\n', 1)[0].strip()
        if name not in NETWORKS:
            continue
        g = lambda key: float(re.search(key + r'[^:]*:\s*([0-9.]+)', block).group(1))
        v = re.search(r'VERDICT: core removal ([A-Z /]+)', block).group(1).strip()
        out[name] = dict(concentration=g('concentration'), participation=g('participation'),
                         bundle=g('bundle size'),
                         predicted={'HELPS': 'helps', 'HURTS': 'hurts'}.get(v, 'no effect'))
    return out


def sign(d):
    return 'helps' if d > EPS else ('hurts' if d < -EPS else 'neutral')


def matches(pred, measured, d):
    return pred == measured if pred != 'no effect' else measured == 'neutral'


def pick_outcome(pick, d):
    """Classify the cut-off pick: 'refused' if it removes nothing, else by the sign of dARI."""
    if pick == 0.0:
        return 'refused'
    return {'helps': 'gain', 'hurts': 'HARM', 'neutral': 'harmless'}[sign(d)]


def main():
    pred = predictions()
    rows = []
    for ds in NETWORKS:
        f = CUT / f'{ds}.csv'
        if not f.exists():
            continue
        c = pd.read_csv(f)
        c = c[c.ranker.isin(['baseline', 'degree'])].sort_values('pct_removed').reset_index(drop=True)
        if 0.0 not in set(c.pct_removed):
            continue
        at = lambda p, col: float(c.loc[c.pct_removed == p, col].iloc[0]) if p in set(c.pct_removed) else np.nan
        pk = picks(c)['absQ_max']
        sc = score(c, pk)
        d5, dp = at(5.0, 'ARI') - at(0.0, 'ARI'), sc['dARI_pick']
        p = pred.get(ds, {})
        rows.append(dict(
            network=ds, predicted=p.get('predicted', '?'),
            concentration=p.get('concentration'), participation=p.get('participation'),
            bundle=p.get('bundle'),
            ARI_0=at(0.0, 'ARI'), ARI_5=at(5.0, 'ARI'), dARI_5=d5, sign_5=sign(d5),
            match_5=matches(p.get('predicted'), sign(d5), d5),
            pick_pct=pk, ARI_pick=sc['ARI_pick'], dARI_pick=dp, pick_outcome=pick_outcome(pk, dp),
            oracle_pct=sc['oracle_pct'], ARI_oracle=sc['ARI_oracle'],
            NMI_0=at(0.0, 'NMI'), NMI_5=at(5.0, 'NMI'), NMI_pick=at(pk, 'NMI'),
            n_comm_0=at(0.0, 'n_comm'), n_comm_5=at(5.0, 'n_comm'),
            ARI_sd_0=at(0.0, 'ARI_std'), ARI_sd_5=at(5.0, 'ARI_std'),
            n_pcts=len(c), n_seeds=int(c.n_seeds.max()), complete=len(c) >= 15))
    T = pd.DataFrame(rows)
    T.to_csv(H / 'heldout_summary.csv', index=False)

    lines = ['Held-out generalization test: pre-registered 3-gate prediction vs measured '
             'sign (Barber-LV, degree ranker, 5 seeds; sign: |dARI| > 0.01)', '',
             f'{"network":<13s} {"predicted":<10s} {"ARI 0%":>7s} {"ARI 5%":>7s} {"dARI":>7s} '
             f'{"sign@5%":>8s} {"ok":>3s} | {"pick":>5s} {"ARI@pick":>8s} {"dARI":>7s} '
             f'{"criterion":>9s} | {"oracle":>6s} {"ARI*":>6s} | {"NMI 0%":>6s} '
             f'{"NMI 5%":>6s} | cells']
    for r in T.itertuples():
        lines.append(f'{r.network:<13s} {r.predicted:<10s} {r.ARI_0:7.3f} {r.ARI_5:7.3f} '
                     f'{r.dARI_5:+7.3f} {r.sign_5:>8s} {"yes" if r.match_5 else "NO":>3s} | '
                     f'{r.pick_pct:5.1f} {r.ARI_pick:8.3f} {r.dARI_pick:+7.3f} {r.pick_outcome:>9s} '
                     f'| {r.oracle_pct:6.1f} {r.ARI_oracle:6.3f} | '
                     f'{r.NMI_0:6.3f} {r.NMI_5:6.3f} | {r.n_pcts}{"" if r.complete else " (partial)"}')
    if len(T):
        n_harm = int((T.pick_outcome == 'HARM').sum()); n_gain = int((T.pick_outcome == 'gain').sum())
        n_ref = int((T.pick_outcome == 'refused').sum())
        lines += ['', f'pre-registered sign test at the fixed 5 % dose: {int(T.match_5.sum())}/{len(T)} correct',
                  f'cut-off criterion: harmful picks {n_harm}/{len(T)}, gains realised {n_gain}, '
                  f'refusals {n_ref}, harmless removals {len(T) - n_harm - n_gain - n_ref}']
    (H / 'heldout_summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    md = ['| network | predicted | ARI 0 % | ARI 5 % | ΔARI 5 % | sign at 5 % | cut-off pick | ARI at pick | ΔARI at pick | criterion outcome | oracle | NMI 0 % -> 5 % | groups 0 % -> 5 % |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in T.itertuples():
        ok5 = '' if r.match_5 else ' ✗'
        md.append(f'| {NAMES[r.network]} | {r.predicted} | {r.ARI_0:.3f} ± {r.ARI_sd_0:.3f} | '
                  f'{r.ARI_5:.3f} ± {r.ARI_sd_5:.3f} | {r.dARI_5:+.3f} | {r.sign_5}{ok5} | '
                  f'{r.pick_pct:g} % | {r.ARI_pick:.3f} | {r.dARI_pick:+.3f} | {r.pick_outcome} | '
                  f'{r.ARI_oracle:.3f} at {r.oracle_pct:g} % | {r.NMI_0:.3f} -> {r.NMI_5:.3f} | '
                  f'{r.n_comm_0:.0f} -> {r.n_comm_5:.0f} |')
    (H / 'heldout_summary.md').write_text('\n'.join(md) + '\n')


if __name__ == '__main__':
    main()
