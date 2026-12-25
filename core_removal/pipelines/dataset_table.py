import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from core_removal.pipelines.characterize_core import load
from core_removal.pipelines.rewiring_lib import degrees, edge_concentration

SEVEN = ['newsgroups', 'recipes', 'lego', 'protein', 'mtg', 'coauthorship', 'corporate']
HELD_OUT = ['movielens', 'pollinators', 'sider', 'debian', 'airports']
OUT = ROOT / 'core_removal/output/dataset_table.csv'


def row(ds):
    """Summary statistics of one dataset for the dataset table."""
    data, _ = load(ds, exclude_nonbuilding=(ds == 'lego'))
    inc, set_list = data['incidence'], data['set_list']
    labels = np.asarray(data['set_theme_labels'])
    deg_set, deg_part = degrees(inc)
    top_item = max(deg_part, key=deg_part.get)
    return {
        'network': ds, 'group': 'held-out' if ds in HELD_OUT else 'original',
        'objects': len(set_list), 'items': len(deg_part), 'edges': sum(deg_set.values()),
        'label_groups': len(set(int(x) for x in labels if x >= 0)),
        'labelled_share': round(float((labels >= 0).mean()), 3),
        'top_item': str(top_item),
        'top_item_share_of_objects': round(deg_part[top_item] / len(set_list), 3),
        'concentration_top5': round(edge_concentration(inc, 0.05, deg_part), 3),
        'median_bundle': float(np.median([len(inc[s]) for s in set_list])),
    }


def main():
    wanted = sys.argv[1:] or SEVEN + HELD_OUT
    rows = []
    for ds in wanted:
        rows.append(row(ds))
        print(f"{ds:13s} {rows[-1]['objects']:>7,} objects  {rows[-1]['items']:>8,} items  "
              f"{rows[-1]['edges']:>10,} edges  {rows[-1]['label_groups']:>4} groups", flush=True)
    df = pd.DataFrame(rows)
    if not sys.argv[1:]:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT, index=False)
        print(f'saved {OUT}')
    print(df.drop(columns=['top_item']).to_string(index=False))


if __name__ == '__main__':
    main()
