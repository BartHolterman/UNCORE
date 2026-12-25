import sys
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR     = PROJECT_ROOT / 'data' / 'recipes'

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import largest_bipartite_cc, get_set_theme_labels

MIN_INGREDIENTS = 2


def load_recipes_bipartite(data_dir: Path = DATA_DIR,
                           min_ingredients: int = MIN_INGREDIENTS,
                           verbose: bool = True) -> Dict[str, Any]:
    """Recipes as sets, ingredients as parts, labelled by cuisine; same dict as load_data.build_snapshot."""
    records = json.load(open(data_dir / 'train.json', encoding='utf-8'))

    recipe_cuisine: Dict[str, str] = {}
    incidence_full: Dict[str, set] = {}
    for r in records:
        ings = set(r['ingredients'])
        if len(ings) < min_ingredients:
            continue
        rid = f"r{r['id']}"
        incidence_full[rid] = ings
        recipe_cuisine[rid] = r['cuisine']

    gcc_recipes, gcc_ings = largest_bipartite_cc(incidence_full)
    incidence = {s: incidence_full[s] for s in gcc_recipes}

    set_list  = sorted(incidence.keys())
    part_list = sorted(gcc_ings)

    labels_present = sorted({recipe_cuisine[s] for s in set_list})
    label_to_id = {lab: i for i, lab in enumerate(labels_present)}
    themes_df = pd.DataFrame({
        'top_theme_id':   [label_to_id[l] for l in labels_present],
        'top_theme_name': labels_present,
    })

    sets_df = pd.DataFrame({
        'set_num':        set_list,
        'top_theme_id':   [label_to_id[recipe_cuisine[s]] for s in set_list],
        'top_theme_name': [recipe_cuisine[s] for s in set_list],
        'name':           set_list,
    })
    set_theme_labels = get_set_theme_labels(set_list, sets_df)

    rows = [(s, ing) for s, ings in incidence.items() for ing in ings]
    sp = pd.DataFrame(rows, columns=['set_num', 'part_num'])
    sp['top_theme_id']   = sp['set_num'].map(lambda s: label_to_id[recipe_cuisine[s]])
    sp['top_theme_name'] = sp['set_num'].map(recipe_cuisine)
    set_parts_df = sp

    dom = (set_parts_df.groupby(['part_num', 'top_theme_id']).size()
           .reset_index(name='n'))
    idx = dom.groupby('part_num')['n'].idxmax()
    dom_map = dict(zip(dom.loc[idx, 'part_num'], dom.loc[idx, 'top_theme_id']))
    theme_labels = np.array([int(dom_map.get(p, -1)) for p in part_list], dtype=int)

    if verbose:
        n_edges = sum(len(ps) for ps in incidence.values())
        print(f"Loaded recipes bipartite graph:")
        print(f"  Recipes (sets):     {len(set_list)}")
        print(f"  Ingredients (parts):{len(part_list)}")
        print(f"  Incidences:         {n_edges}")
        print(f"  Cuisines:           {len(labels_present)}")
        print(f"  Recipes w/ label:   {(set_theme_labels >= 0).mean():.1%}")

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
        'config': {'min_ingredients': min_ingredients, 'data_dir': str(data_dir)},
    }


if __name__ == '__main__':
    import time
    t0 = time.time()
    data = load_recipes_bipartite()
    print(f"  loaded in {time.time() - t0:.1f}s")
    sizes = [len(ps) for ps in data['incidence'].values()]
    print(f"  recipe sizes: min={min(sizes)} max={max(sizes)} "
          f"mean={np.mean(sizes):.1f} median={np.median(sizes):.0f}")
    deg = data['set_parts_df'].groupby('part_num')['set_num'].nunique()
    print(f"  ingredient degree: max={deg.max()} mean={deg.mean():.2f}")
    print(f"  top ingredients: {deg.sort_values(ascending=False).head(8).to_dict()}")
    print(data['sets_df']['top_theme_name'].value_counts().head())
