import sys
from pathlib import Path
from typing import Dict, Any, Tuple
from collections import defaultdict, deque
import csv

import numpy as np
import pandas as pd

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR     = PROJECT_ROOT / 'data' / 'protein'

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import largest_bipartite_cc, get_set_theme_labels

MIN_SUBUNITS = 2
ORGANISM = 'Human'

CANONICAL = {
    'GO:0005634': 'nucleus',
    'GO:0005694': 'chromosome',
    'GO:0005737': 'cytoplasm',
    'GO:0005829': 'cytosol',
    'GO:0005739': 'mitochondrion',
    'GO:0005783': 'endoplasmic reticulum',
    'GO:0005794': 'Golgi apparatus',
    'GO:0005886': 'plasma membrane',
    'GO:0005856': 'cytoskeleton',
    'GO:0005768': 'endosome',
    'GO:0005764': 'lysosome',
    'GO:0005777': 'peroxisome',
    'GO:0005576': 'extracellular region',
    'GO:0005840': 'ribosome',
    'GO:0005929': 'cilium',
    'GO:0005773': 'vacuole',
}


def _parse_go(obo_path: Path):
    """Parse a GO .obo file into (namespace, name, parents) dicts; parents follow is_a and part_of."""
    ns, name, parents = {}, {}, defaultdict(set)
    cur = None

    def commit(c):
        if c and 'id' in c:
            ns[c['id']] = c.get('ns')
            name[c['id']] = c.get('name')

    for line in open(obo_path, encoding='utf-8'):
        line = line.rstrip('\n')
        if line == '[Term]':
            commit(cur)
            cur = {}
        elif cur is None:
            continue
        elif line.startswith('id: GO:'):
            cur['id'] = line[4:]
        elif line.startswith('namespace:'):
            cur['ns'] = line.split(' ', 1)[1]
        elif line.startswith('name:'):
            cur['name'] = line.split(' ', 1)[1]
        elif line.startswith('is_a:') and 'id' in cur:
            parents[cur['id']].add(line.split()[1])
        elif line.startswith('relationship: part_of') and 'id' in cur:
            parents[cur['id']].add(line.split()[2])
    commit(cur)
    return ns, name, parents


def _build_compartment_map(obo_path: Path) -> Tuple[set, dict]:
    """Map each cellular_component GO term to its nearest CANONICAL compartment ancestor."""
    ns, name, parents = _parse_go(obo_path)
    cc_terms = {g for g, v in ns.items() if v == 'cellular_component'}
    comp = {}
    for t in cc_terms:
        seen, q = {t}, deque([t])
        found = None
        while q:
            n = q.popleft()
            if n in CANONICAL:
                found = CANONICAL[n]
                break
            for p in parents.get(n, ()):
                if p not in seen:
                    seen.add(p)
                    q.append(p)
        if found:
            comp[t] = found
    return cc_terms, comp


def load_protein_bipartite(data_dir: Path = DATA_DIR,
                           min_subunits: int = MIN_SUBUNITS,
                           organism: str = ORGANISM,
                           verbose: bool = True) -> Dict[str, Any]:
    """CORUM complexes as sets, subunits as parts, labelled by the first GO term that maps to a compartment."""
    cc_terms, comp_map = _build_compartment_map(data_dir / 'go-basic.obo')

    incidence_full: Dict[str, set] = {}
    complex_label: Dict[str, str] = {}
    rows = csv.DictReader(open(data_dir / 'allComplexes.txt', encoding='utf-8'),
                          delimiter='\t')
    for r in rows:
        if r['Organism'] != organism:
            continue
        subs = {s for s in r['subunits(UniProt IDs)'].split(';') if s}
        if len(subs) < min_subunits:
            continue
        cid = f"c{r['ComplexID']}"
        incidence_full[cid] = subs
        gids = [g for g in r['GO ID'].split(';') if g]
        for g in gids:
            if g in comp_map:
                complex_label[cid] = comp_map[g]
                break

    gcc_sets, gcc_parts = largest_bipartite_cc(incidence_full)
    incidence = {s: incidence_full[s] for s in gcc_sets}

    set_list  = sorted(incidence.keys())
    part_list = sorted(gcc_parts)

    labels_present = sorted({complex_label[s] for s in set_list if s in complex_label})
    label_to_id = {lab: i for i, lab in enumerate(labels_present)}
    themes_df = pd.DataFrame({
        'top_theme_id':   [label_to_id[l] for l in labels_present],
        'top_theme_name': labels_present,
    })

    def lab_id(s):
        return label_to_id[complex_label[s]] if s in complex_label else -1

    def lab_name(s):
        return complex_label.get(s, '(unlabeled)')

    sets_df = pd.DataFrame({
        'set_num':        set_list,
        'top_theme_id':   [lab_id(s) for s in set_list],
        'top_theme_name': [lab_name(s) for s in set_list],
        'name':           set_list,
    })
    set_theme_labels = get_set_theme_labels(set_list, sets_df)

    rows_e = [(s, p) for s, ps in incidence.items() for p in ps]
    sp = pd.DataFrame(rows_e, columns=['set_num', 'part_num'])
    sp['top_theme_id']   = sp['set_num'].map(lab_id)
    sp['top_theme_name'] = sp['set_num'].map(lab_name)
    set_parts_df = sp

    dom = (set_parts_df[set_parts_df.top_theme_id >= 0]
           .groupby(['part_num', 'top_theme_id']).size().reset_index(name='n'))
    if len(dom):
        idx = dom.groupby('part_num')['n'].idxmax()
        dom_map = dict(zip(dom.loc[idx, 'part_num'], dom.loc[idx, 'top_theme_id']))
    else:
        dom_map = {}
    theme_labels = np.array([int(dom_map.get(p, -1)) for p in part_list], dtype=int)

    if verbose:
        n_edges = sum(len(ps) for ps in incidence.values())
        print(f"Loaded CORUM protein-complex bipartite graph ({organism}):")
        print(f"  Complexes (sets):   {len(set_list)}")
        print(f"  Proteins (parts):   {len(part_list)}")
        print(f"  Memberships:        {n_edges}")
        print(f"  Compartments:       {len(labels_present)}")
        print(f"  Complexes w/ label: {(set_theme_labels >= 0).mean():.1%}")

    return {
        'incidence':        incidence,
        'part_list':        part_list,
        'set_list':         set_list,
        'set_parts_df':     set_parts_df,
        'parts_df':         pd.DataFrame({'part_num': part_list}),
        'sets_df':          sets_df,
        'themes_df':        themes_df,
        'theme_labels':     theme_labels,
        'set_theme_labels': set_theme_labels,
        'config': {'min_subunits': min_subunits, 'organism': organism,
                   'data_dir': str(data_dir)},
    }


if __name__ == '__main__':
    import time
    t0 = time.time()
    data = load_protein_bipartite()
    print(f"  loaded in {time.time() - t0:.1f}s")
    sizes = [len(ps) for ps in data['incidence'].values()]
    print(f"  complex sizes (subunits): min={min(sizes)} max={max(sizes)} "
          f"mean={np.mean(sizes):.1f} median={np.median(sizes):.0f}")
    deg = data['set_parts_df'].groupby('part_num')['set_num'].nunique()
    print(f"  protein degree: max={deg.max()} mean={deg.mean():.2f}")
    print("  compartment label counts:")
    print(data['sets_df']['top_theme_name'].value_counts())
