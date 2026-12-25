import gzip
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.load_data import largest_bipartite_cc, get_set_theme_labels

DATA = ROOT / 'data' / 'heldout'
SOURCES = {
    'movielens/ml-1m.zip': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip',
    'pollinators/plant_pol_robertson.csv.zip':
        'https://networks.skewed.de/net/plant_pol_robertson/files/plant_pol_robertson.csv.zip',
    'sider/meddra_all_se.tsv.gz': 'https://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz',
    'sider/drug_atc.tsv': 'https://sideeffects.embl.de/media/download/drug_atc.tsv',
    'sider/drug_names.tsv': 'https://sideeffects.embl.de/media/download/drug_names.tsv',
    'debian/Packages.gz': 'https://deb.debian.org/debian/dists/stable/main/binary-amd64/Packages.gz',
    'airports/routes.dat': 'https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat',
    'airports/airports.dat': 'https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat',
    'airports/airlines.dat': 'https://raw.githubusercontent.com/jpatokal/openflights/master/data/airlines.dat',
}


def fetch():
    """Download SOURCES into data/heldout and unzip the archives."""
    for rel, url in SOURCES.items():
        out = DATA / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['curl', '-sL', '-m', '300', '-o', str(out), url], check=True)
        print(f'  {rel:<45s} {out.stat().st_size:>12,} B')
    for z in ('movielens/ml-1m.zip', 'pollinators/plant_pol_robertson.csv.zip'):
        subprocess.run(['unzip', '-oq', str(DATA / z), '-d', str((DATA / z).parent)], check=True)


def _snapshot(incidence_full: Dict[str, set], set_label: Dict[str, str], name: str,
              config: dict, verbose: bool = True) -> Dict[str, Any]:
    """Restrict to the largest CC and build the load_data.build_snapshot dict; unlabelled sets get -1."""
    gcc_sets, gcc_parts = largest_bipartite_cc(incidence_full)
    incidence = {s: incidence_full[s] for s in gcc_sets}
    set_list = sorted(incidence.keys())
    part_list = sorted(gcc_parts)

    labels_present = sorted({set_label[s] for s in set_list if s in set_label})
    label_to_id = {lab: i for i, lab in enumerate(labels_present)}
    themes_df = pd.DataFrame({'top_theme_id': [label_to_id[l] for l in labels_present],
                              'top_theme_name': labels_present})
    lab_id = lambda s: label_to_id[set_label[s]] if s in set_label else -1
    lab_name = lambda s: set_label.get(s, '(unlabeled)')
    sets_df = pd.DataFrame({'set_num': set_list,
                            'top_theme_id': [lab_id(s) for s in set_list],
                            'top_theme_name': [lab_name(s) for s in set_list],
                            'name': set_list})
    set_theme_labels = get_set_theme_labels(set_list, sets_df)

    sp = pd.DataFrame([(s, p) for s, ps in incidence.items() for p in ps],
                      columns=['set_num', 'part_num'])
    sp['top_theme_id'] = sp['set_num'].map(lab_id)
    sp['top_theme_name'] = sp['set_num'].map(lab_name)
    dom = (sp[sp.top_theme_id >= 0].groupby(['part_num', 'top_theme_id']).size()
           .reset_index(name='n'))
    if len(dom):
        idx = dom.groupby('part_num')['n'].idxmax()
        dom_map = dict(zip(dom.loc[idx, 'part_num'], dom.loc[idx, 'top_theme_id']))
    else:
        dom_map = {}
    theme_labels = np.array([int(dom_map.get(p, -1)) for p in part_list], dtype=int)

    if verbose:
        n_edges = sum(len(ps) for ps in incidence.values())
        dp = Counter(p for ps in incidence.values() for p in ps)
        top = sorted(dp.values(), reverse=True)
        k = max(1, len(top) // 20)
        print(f'Loaded {name} bipartite graph (largest CC):')
        print(f'  sets {len(set_list):,} (of {len(incidence_full):,}), parts {len(part_list):,}, '
              f'edges {n_edges:,}')
        print(f'  labels {len(labels_present)}, sets labelled {(set_theme_labels >= 0).mean():.1%}')
        print(f'  top-5% parts carry {sum(top[:k]) / n_edges:.1%} of edges; max part degree '
              f'{top[0]:,} = {top[0] / len(set_list):.1%} of sets')
    return {'incidence': incidence, 'part_list': part_list, 'set_list': set_list,
            'set_parts_df': sp, 'parts_df': pd.DataFrame({'part_num': part_list}),
            'sets_df': sets_df, 'themes_df': themes_df, 'theme_labels': theme_labels,
            'set_theme_labels': set_theme_labels, 'config': dict(config, data_dir=str(DATA))}


def load_movielens_bipartite(label: str = 'single_genre', verbose: bool = True):
    """Movies as sets, raters as parts; 'single_genre' labels only single-genre movies, 'first_genre' all."""
    d = DATA / 'movielens' / 'ml-1m'
    movies = pd.read_csv(d / 'movies.dat', sep='::', engine='python', header=None,
                         names=['mid', 'title', 'genres'], encoding='latin-1')
    ratings = pd.read_csv(d / 'ratings.dat', sep='::', engine='python', header=None,
                          names=['uid', 'mid', 'r', 't'])
    inc = defaultdict(set)
    for mid, uid in zip(ratings.mid, ratings.uid):
        inc[f'm{mid}'].add(f'u{uid}')
    lab = {}
    for mid, g in zip(movies.mid, movies.genres):
        gs = g.split('|')
        if label == 'single_genre' and len(gs) == 1:
            lab[f'm{mid}'] = gs[0]
        elif label == 'first_genre':
            lab[f'm{mid}'] = gs[0]
    return _snapshot(dict(inc), lab, 'MovieLens-1M movies x raters', dict(label=label), verbose)


def load_pollinators_bipartite(label: str = 'family', verbose: bool = True):
    """Plants as sets, pollinators as parts, plants labelled by the `label` node column."""
    d = DATA / 'pollinators'
    nodes = pd.read_csv(d / 'nodes.csv', skipinitialspace=True)
    nodes.columns = [c.strip('# ').strip() for c in nodes.columns]
    edges = pd.read_csv(d / 'edges.csv')
    edges.columns = [c.strip('# ').strip() for c in edges.columns]
    is_pol = dict(zip(nodes['index'], nodes.is_pollinator.astype(int)))
    name = dict(zip(nodes['index'], nodes['name']))
    fam = dict(zip(nodes['index'], nodes[label]))
    inc = defaultdict(set)
    for a, b in zip(edges.source, edges.target):
        plant, pol = (a, b) if is_pol[a] == 0 else (b, a)
        inc[name[plant]].add(name[pol])
    lab = {name[i]: fam[i] for i in nodes['index'] if is_pol[i] == 0 and isinstance(fam[i], str)}
    return _snapshot(dict(inc), lab, 'Robertson plants x pollinators', dict(label=label), verbose)


def load_sider_bipartite(label: str = 'atc1', verbose: bool = True):
    """Drugs as sets, side effects as parts, labelled by ATC level 1 when unique; adds part_names/set_names."""
    d = DATA / 'sider'
    se = pd.read_csv(d / 'meddra_all_se.tsv.gz', sep='\t', header=None,
                     names=['flat', 'stereo', 'umls', 'type', 'umls_se', 'name'])
    se = se[se.type == 'PT']
    inc = defaultdict(set)
    for f, s in zip(se.flat, se.umls_se):
        inc[f].add(s)
    atc = pd.read_csv(d / 'drug_atc.tsv', sep='\t', header=None, names=['flat', 'atc'])
    atc['l1'] = atc.atc.str[0]
    g = atc.groupby('flat').l1.agg(lambda s: sorted(set(s)))
    lab = {f: ls[0] for f, ls in g.items() if len(ls) == 1}
    names = pd.read_csv(d / 'drug_names.tsv', sep='\t', header=None, names=['flat', 'name'])
    out = _snapshot(dict(inc), lab, 'SIDER drugs x side effects', dict(label=label), verbose)
    out['part_names'] = dict(zip(se.umls_se, se.name))
    out['set_names'] = dict(zip(names.flat, names.name))
    return out


def load_debian_bipartite(verbose: bool = True):
    """Packages as sets, (Pre-)Depends as parts (first alternative only), labelled by section."""
    pk, sec, cur = {}, {}, None
    with gzip.open(DATA / 'debian' / 'Packages.gz', 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('Package:'):
                cur = line.split(':', 1)[1].strip(); pk[cur] = set()
            elif line.startswith('Section:'):
                sec[cur] = line.split(':', 1)[1].strip().split('/')[-1]
            elif line.startswith(('Depends:', 'Pre-Depends:')):
                for item in line.split(':', 1)[1].split(','):
                    name = re.sub(r'\s*\(.*?\)', '', item.split('|')[0]).strip().split(':')[0]
                    if name:
                        pk[cur].add(name)
    inc = {p: deps for p, deps in pk.items() if deps}
    return _snapshot(inc, sec, 'Debian packages x dependencies', dict(label='section'), verbose)


def load_airports_bipartite(label: str = 'country', verbose: bool = True):
    """Airports as sets, airlines flying from/to them as parts, labelled by country or tz region."""
    d = DATA / 'airports'
    cols = ['id', 'name', 'city', 'country', 'iata', 'icao', 'lat', 'lon', 'alt', 'tz', 'dst',
            'tzdb', 'type', 'source']
    ap = pd.read_csv(d / 'airports.dat', header=None, names=cols, na_values=['\\N'])
    rt = pd.read_csv(d / 'routes.dat', header=None, na_values=['\\N'],
                     names=['airline', 'airline_id', 'src', 'src_id', 'dst', 'dst_id',
                            'codeshare', 'stops', 'equip'])
    inc = defaultdict(set)
    for al, s, t in zip(rt.airline, rt.src, rt.dst):
        if isinstance(al, str):
            inc[s].add(al); inc[t].add(al)
    ap = ap.dropna(subset=['iata']).drop_duplicates('iata')
    if label == 'country':
        lab = dict(zip(ap.iata, ap.country))
    else:
        lab = {i: tz.split('/')[0] for i, tz in zip(ap.iata, ap.tzdb) if isinstance(tz, str)}
    lab = {k: v for k, v in lab.items() if isinstance(v, str)}
    return _snapshot(dict(inc), lab, 'OpenFlights airports x airlines', dict(label=label), verbose)


LOADERS = {'movielens': load_movielens_bipartite, 'pollinators': load_pollinators_bipartite,
           'sider': load_sider_bipartite, 'debian': load_debian_bipartite,
           'airports': load_airports_bipartite}

if __name__ == '__main__':
    if '--fetch' in sys.argv:
        fetch()
    for name, fn in LOADERS.items():
        fn(verbose=True)
        print()
