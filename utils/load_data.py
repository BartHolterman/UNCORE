import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, Any, Iterable, Iterator, Optional, Tuple

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR     = PROJECT_ROOT / 'data'

EXCLUDED_THEMES = {
    'Gear', 'Books', 'Service Packs', 'Bulk Bricks', 'Xtra', 'Value Packs',
    'Duplo', 'Quatro', 'Primo', 'Belville', 'Scala', 'Fabuland', 'Clikits',
    'Educational and Dacta', 'Promotional', 'Other', 'Modulex', 'Znap',
}

EXCLUDED_PART_CATEGORIES = {
    'Stickers', 'Gear Parts', 'Pen & Watch', 'Non-System Parts',
    'HO Scale', 'Znap',
    'Duplo, Quatro and Primo', 'Belville, Scala and Fabuland', 'Clikits',
    'Non-Buildable Figures (Duplo, Fabuland, etc)', 'Modulex', 'Other',
}


def resolve_top_level_themes(themes_df: pd.DataFrame) -> pd.DataFrame:
    """Add top_theme_id/top_theme_name by following parent_id up to each theme's root."""
    themes = themes_df.copy()

    parent_map = dict(zip(themes['id'], themes['parent_id']))
    name_map   = dict(zip(themes['id'], themes['name']))

    def find_root(theme_id):
        visited = set()
        current = theme_id
        while True:
            parent = parent_map.get(current)
            if pd.isna(parent) or parent is None or current in visited:
                return current
            visited.add(current)
            current = int(parent)

    themes['top_theme_id']   = themes['id'].apply(find_root)
    themes['top_theme_name'] = themes['top_theme_id'].map(name_map)

    return themes


def transpose_incidence(incidence: dict) -> dict:
    dual = defaultdict(set)
    for set_num, parts in incidence.items():
        for p in parts:
            dual[p].add(set_num)
    return dict(dual)


def largest_bipartite_cc(incidence: dict) -> tuple:
    """Return (sets, parts) of the largest connected component of the set -> parts incidence."""
    part_to_sets = defaultdict(set)
    for s, ps in incidence.items():
        for p in ps:
            part_to_sets[p].add(s)

    seen_sets = set()
    best = (set(), set())
    for start in incidence:
        if start in seen_sets:
            continue
        comp_sets, comp_parts = set(), set()
        stack = [('s', start)]
        while stack:
            kind, node = stack.pop()
            if kind == 's':
                if node in comp_sets:
                    continue
                comp_sets.add(node)
                for p in incidence[node]:
                    if p not in comp_parts:
                        stack.append(('p', p))
            else:
                if node in comp_parts:
                    continue
                comp_parts.add(node)
                for s in part_to_sets[node]:
                    if s not in comp_sets:
                        stack.append(('s', s))
        seen_sets |= comp_sets
        if len(comp_sets) + len(comp_parts) > len(best[0]) + len(best[1]):
            best = (comp_sets, comp_parts)
    return best


def get_set_theme_labels(set_list: list, sets_df: pd.DataFrame) -> np.ndarray:
    theme_map = dict(zip(sets_df['set_num'], sets_df['top_theme_id']))
    labels = np.array([int(theme_map.get(s, -1)) for s in set_list])
    return labels


def load_raw_tables(data_dir: Path = DATA_DIR,
                    exclude_nonbuilding: bool = False) -> Dict[str, pd.DataFrame]:
    """Load the LEGO CSVs into sets/parts/themes tables plus set_parts (minifig parts attributed to their set).
    exclude_nonbuilding drops spare parts and the EXCLUDED_THEMES / EXCLUDED_PART_CATEGORIES."""
    sets_df          = pd.read_csv(data_dir / 'sets.csv')
    parts_df         = pd.read_csv(data_dir / 'parts.csv')
    inventories      = pd.read_csv(data_dir / 'inventories.csv')
    inventory_parts  = pd.read_csv(data_dir / 'inventory_parts.csv')
    inventory_mfigs  = pd.read_csv(data_dir / 'inventory_minifigs.csv')
    themes_df        = pd.read_csv(data_dir / 'themes.csv')
    part_cats_df     = pd.read_csv(data_dir / 'part_categories.csv')

    themes_df = resolve_top_level_themes(themes_df)

    sets_df = sets_df.merge(
        themes_df[['id', 'top_theme_id', 'top_theme_name']],
        left_on='theme_id', right_on='id', how='left',
        suffixes=('', '_theme')
    )
    if 'id_theme' in sets_df.columns:
        sets_df = sets_df.drop(columns=['id_theme'])

    if exclude_nonbuilding:
        inventory_parts = inventory_parts[~inventory_parts['is_spare']]
        sets_df = sets_df[~sets_df['top_theme_name'].isin(EXCLUDED_THEMES)]
        excl_cat_ids = set(part_cats_df.loc[
            part_cats_df['name'].isin(EXCLUDED_PART_CATEGORIES), 'id'])
        excl_part_nums = set(parts_df.loc[
            parts_df['part_cat_id'].isin(excl_cat_ids), 'part_num'])
        parts_df = parts_df[~parts_df['part_cat_id'].isin(excl_cat_ids)]
    else:
        excl_part_nums = set()

    valid_set_nums = set(sets_df['set_num'])

    inv_v1 = inventories[inventories['version'] == 1]
    is_fig = inv_v1['set_num'].astype(str).str.startswith('fig-')

    set_inv = inv_v1[~is_fig & inv_v1['set_num'].isin(valid_set_nums)][
        ['id', 'set_num']]
    fig_inv = inv_v1[is_fig][['id', 'set_num']].rename(columns={'set_num': 'fig_num'})

    direct = inventory_parts.merge(
        set_inv, left_on='inventory_id', right_on='id'
    )[['set_num', 'part_num', 'color_id']]

    fig_parts = inventory_parts.merge(
        fig_inv, left_on='inventory_id', right_on='id'
    )[['fig_num', 'part_num', 'color_id']]

    fig_to_set = inventory_mfigs.merge(
        set_inv, left_on='inventory_id', right_on='id'
    )[['fig_num', 'set_num']]

    minifig_resolved = fig_parts.merge(fig_to_set, on='fig_num')[
        ['set_num', 'part_num', 'color_id']]

    combined = pd.concat([direct, minifig_resolved], ignore_index=True)

    set_parts = combined.merge(
        sets_df[['set_num', 'theme_id', 'top_theme_id', 'top_theme_name',
                 'name', 'year']],
        on='set_num', how='inner'
    )

    if excl_part_nums:
        set_parts = set_parts[~set_parts['part_num'].isin(excl_part_nums)]

    return {
        'sets_df':   sets_df,
        'parts_df':  parts_df,
        'themes_df': themes_df,
        'set_parts': set_parts,
        'data_dir':  data_dir,
    }


def _dominant_part_themes(set_parts: pd.DataFrame, gcc_parts: set) -> Dict[Any, int]:
    """Map each part to the top-level theme it appears in most often."""
    df = set_parts[['part_num', 'top_theme_id']].dropna()
    if df.empty:
        return {}
    df = df[df['part_num'].isin(gcc_parts)]
    if df.empty:
        return {}
    df = df.assign(top_theme_id=df['top_theme_id'].astype(int))
    counts = (df.groupby(['part_num', 'top_theme_id']).size()
              .reset_index(name='n'))
    idx = counts.groupby('part_num')['n'].idxmax()
    return dict(zip(counts.loc[idx, 'part_num'], counts.loc[idx, 'top_theme_id']))


def build_snapshot(raw: Dict[str, Any], year_cutoff: Optional[int] = None,
                   verbose: bool = True,
                   with_labels: bool = True) -> Dict[str, Any]:
    """Build the set -> parts incidence (largest CC, sets up to year_cutoff) with part and set theme labels.
    Returns dict: incidence, set_list, part_list, theme_labels (per part), set_theme_labels (per set), tables."""
    sets_df   = raw['sets_df']
    parts_df  = raw['parts_df']
    themes_df = raw['themes_df']
    set_parts = raw['set_parts']

    if year_cutoff is not None:
        set_parts = set_parts[set_parts['year'] <= year_cutoff]
        sets_df   = sets_df[sets_df['year'] <= year_cutoff]

    incidence = {s: set(g) for s, g in
                 set_parts.groupby('set_num')['part_num']}

    if not incidence:
        return {
            'incidence':        {},
            'part_list':        [],
            'set_list':         [],
            'set_parts_df':     set_parts,
            'parts_df':         parts_df,
            'sets_df':          sets_df,
            'themes_df':        themes_df,
            'theme_labels':     np.array([], dtype=int),
            'set_theme_labels': np.array([], dtype=int),
            'config': {'year_cutoff': year_cutoff, 'data_dir': str(raw.get('data_dir'))},
        }

    gcc_sets, gcc_parts = largest_bipartite_cc(incidence)
    incidence = {s: incidence[s] for s in gcc_sets}

    part_list = sorted(gcc_parts)
    set_list  = sorted(incidence.keys())

    if with_labels:
        dominant = _dominant_part_themes(set_parts, gcc_parts)
        theme_labels = np.array([int(dominant.get(p, -1)) for p in part_list],
                                dtype=int)
        set_theme_labels = get_set_theme_labels(set_list, sets_df)
    else:
        theme_labels     = np.array([], dtype=int)
        set_theme_labels = np.array([], dtype=int)

    if verbose:
        cutoff_str = f" (year <= {year_cutoff})" if year_cutoff is not None else ""
        print(f"Loaded LEGO bipartite graph{cutoff_str}:")
        print(f"  Parts: {len(part_list)}")
        print(f"  Sets:  {len(set_list)}")
        print(f"  Incidences: {sum(len(ps) for ps in incidence.values())}")
        if with_labels:
            n_themes_used = len(set(theme_labels[theme_labels >= 0]))
            print(f"  Top-level themes: {n_themes_used}")

    return {
        'incidence':        incidence,
        'part_list':        part_list,
        'set_list':         set_list,
        'set_parts_df':     set_parts,
        'parts_df':         parts_df,
        'sets_df':          sets_df,
        'themes_df':        themes_df,
        'theme_labels':     theme_labels,
        'set_theme_labels': set_theme_labels,
        'config': {'year_cutoff': year_cutoff, 'data_dir': str(raw.get('data_dir'))},
    }


def load_lego_bipartite(data_dir: Path = DATA_DIR,
                        year_cutoff: Optional[int] = None,
                        verbose: bool = True,
                        exclude_nonbuilding: bool = False) -> Dict[str, Any]:
    return build_snapshot(
        load_raw_tables(data_dir, exclude_nonbuilding=exclude_nonbuilding),
        year_cutoff=year_cutoff, verbose=verbose)


def iterate_snapshots(years: Iterable[int],
                      raw: Optional[Dict[str, Any]] = None,
                      data_dir: Path = DATA_DIR,
                      verbose: bool = False,
                      with_labels: bool = False,
                      exclude_nonbuilding: bool = False) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield (year, snapshot) of the cumulative graph up to each year, loading the raw tables once."""
    if raw is None:
        raw = load_raw_tables(data_dir, exclude_nonbuilding=exclude_nonbuilding)
    for y in years:
        yield int(y), build_snapshot(raw, year_cutoff=int(y),
                                     verbose=verbose, with_labels=with_labels)


def compute_part_introduction_years(set_parts_df: pd.DataFrame) -> pd.DataFrame:
    """Per part: first year it appears (intro_year) and how many sets used it that year (n_intro_sets)."""
    df = set_parts_df.dropna(subset=['year'])
    intro = (df.groupby('part_num')['year'].min()
             .astype(int).rename('intro_year').reset_index())
    merged = df.merge(intro, on='part_num')
    in_intro = merged[merged['year'] == merged['intro_year']]
    counts = (in_intro.groupby('part_num')['set_num']
              .nunique().rename('n_intro_sets').reset_index())
    return intro.merge(counts, on='part_num', how='left')


if __name__ == '__main__':
    data = load_lego_bipartite()

    themes = data['themes_df']
    print(f"\nTheme hierarchy collapse:")
    print(f"  Raw themes: {len(themes)}")
    print(f"  Top-level themes: {themes['top_theme_id'].nunique()}")

    print(f"\n  Examples of collapsed themes:")
    examples = ['Castle', 'Star Wars', 'Technic', 'Trains', 'Disney']
    for name in examples:
        rows = themes[themes['name'] == name]
        if len(rows) > 0:
            for _, row in rows.iterrows():
                print(f"    '{name}' (id={row['id']}) -> "
                      f"top='{row['top_theme_name']}' (id={row['top_theme_id']})")

    sizes = [len(ps) for ps in data['incidence'].values()]
    print(f"\n  Edge sizes: min={min(sizes)}, max={max(sizes)}, "
          f"mean={np.mean(sizes):.1f}, median={np.median(sizes):.0f}")

    tl = data['theme_labels']
    valid = tl >= 0
    print(f"\n  Theme labels: {valid.sum()}/{len(tl)} parts have a label "
          f"({valid.mean():.1%})")
    print(f"  Unique top-level themes assigned: {len(set(tl[valid]))}")
