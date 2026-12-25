import sys
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR     = PROJECT_ROOT / 'data' / 'corporate'

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import largest_bipartite_cc, get_set_theme_labels


def _firm_id(col1: str) -> str:
    return col1.split(' ', 1)[0]


def load_corporate_nodes(data_dir: Path = DATA_DIR,
                         country: Optional[str] = 'GB',
                         label_col: str = 'Sector2',
                         listed_only: bool = False,
                         min_revenue: Optional[float] = None) -> pd.DataFrame:
    """Firm node table filtered by country, listing and revenue, dropping firms with an empty label_col."""
    nodes = pd.read_csv(
        data_dir / 'infilenodes', sep='\t', dtype=str,
        keep_default_na=False, na_values=[],
    )
    if country is not None:
        nodes = nodes[nodes['Country'] == country]
    if listed_only:
        nodes = nodes[nodes['Listed'] == '1']
    if min_revenue is not None:
        rev = pd.to_numeric(nodes['Revenue'].str.replace(',', '').str.strip(),
                            errors='coerce')
        nodes = nodes[rev >= min_revenue]
    nodes = nodes[nodes[label_col].str.strip() != '']
    return nodes.reset_index(drop=True)


def load_corporate_bipartite(data_dir: Path = DATA_DIR,
                             country: Optional[str] = 'GB',
                             label_col: str = 'Sector2',
                             listed_only: bool = False,
                             min_revenue: Optional[float] = None,
                             verbose: bool = True) -> Dict[str, Any]:
    """Firms as sets, persons as parts, labelled by label_col; same dict as load_data.build_snapshot."""
    nodes = load_corporate_nodes(data_dir, country=country,
                                 label_col=label_col, listed_only=listed_only,
                                 min_revenue=min_revenue)
    firm_label = dict(zip(nodes['firmId'], nodes[label_col]))
    firm_name  = dict(zip(nodes['firmId'], nodes['Label']))
    keep_firms = set(firm_label)

    rows = []
    incidence_full: Dict[str, set] = {}
    with open(data_dir / 'infile', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            p = line.rstrip('\n').split('\t')
            if len(p) < 5:
                continue
            firm = _firm_id(p[0])
            if firm not in keep_firms:
                continue
            person = p[1]
            incidence_full.setdefault(firm, set()).add(person)
            rows.append((firm, person))

    gcc_firms, gcc_persons = largest_bipartite_cc(incidence_full)
    incidence = {s: incidence_full[s] for s in gcc_firms}

    set_list  = sorted(incidence.keys())
    part_list = sorted(gcc_persons)

    labels_present = sorted({firm_label[f] for f in set_list})
    label_to_id = {lab: i for i, lab in enumerate(labels_present)}
    themes_df = pd.DataFrame({
        'top_theme_id':   [label_to_id[l] for l in labels_present],
        'top_theme_name': labels_present,
    })

    sets_df = pd.DataFrame({
        'set_num':        set_list,
        'top_theme_id':   [label_to_id[firm_label[f]] for f in set_list],
        'top_theme_name': [firm_label[f] for f in set_list],
        'name':           [firm_name.get(f, f) for f in set_list],
    })
    set_theme_labels = get_set_theme_labels(set_list, sets_df)

    gcc_firm_set = set(set_list)
    sp = pd.DataFrame(
        [(f, pr) for (f, pr) in rows if f in gcc_firm_set],
        columns=['set_num', 'part_num'],
    ).drop_duplicates()
    sp['top_theme_id']   = sp['set_num'].map(lambda f: label_to_id[firm_label[f]])
    sp['top_theme_name'] = sp['set_num'].map(firm_label)
    set_parts_df = sp

    dom = (set_parts_df.groupby(['part_num', 'top_theme_id']).size()
           .reset_index(name='n'))
    idx = dom.groupby('part_num')['n'].idxmax()
    dom_map = dict(zip(dom.loc[idx, 'part_num'], dom.loc[idx, 'top_theme_id']))
    theme_labels = np.array([int(dom_map.get(p, -1)) for p in part_list], dtype=int)

    if verbose:
        n_edges = sum(len(ps) for ps in incidence.values())
        print(f"Loaded corporate bipartite graph (country={country}, "
              f"label={label_col}):")
        print(f"  Firms (sets):   {len(set_list)}")
        print(f"  Persons (parts):{len(part_list)}")
        print(f"  Incidences:     {n_edges}")
        print(f"  Sectors:        {len(labels_present)}")
        print(f"  Firms w/ label: {(set_theme_labels >= 0).mean():.1%}")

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
        'config': {'country': country, 'label_col': label_col,
                   'data_dir': str(data_dir)},
    }


if __name__ == '__main__':
    import time
    t0 = time.time()
    data = load_corporate_bipartite()
    print(f"  loaded in {time.time() - t0:.1f}s")
    sizes = [len(ps) for ps in data['incidence'].values()]
    print(f"  board sizes: min={min(sizes)} max={max(sizes)} "
          f"mean={np.mean(sizes):.1f} median={np.median(sizes):.0f}")
    deg = data['set_parts_df'].groupby('part_num')['set_num'].nunique()
    print(f"  director degree: max={deg.max()} mean={deg.mean():.2f} "
          f">=2 boards: {(deg >= 2).sum()} ({(deg >= 2).mean():.1%})")
    print(f"  sector distribution (top 5):")
    print(data['sets_df']['top_theme_name'].value_counts().head())
