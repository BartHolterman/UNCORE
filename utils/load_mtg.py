import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional, Set

import numpy as np
import pandas as pd

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR     = PROJECT_ROOT / 'data' / 'mtg'

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import largest_bipartite_cc, get_set_theme_labels

DROP_TYPES = frozenset({'Secret Lair Drop', 'MTGO Redemption', 'Box Set'})
MIN_CARDS  = 3
WUBRG      = 'WUBRG'


def _color_identity_label(cards: list) -> str:
    ident: Set[str] = set()
    for c in cards:
        ident |= set(c.get('colorIdentity') or [])
    return ''.join(x for x in WUBRG if x in ident) or 'Colorless'


def _set_label(deck: dict) -> str:
    """Alphabetically first source set code of the deck."""
    codes = deck.get('sourceSetCodes') or [deck.get('code')]
    codes = [c for c in codes if c]
    return sorted(set(codes))[0] if codes else 'UNKNOWN'


def load_mtg_decks(data_dir: Path = DATA_DIR,
                   label: str = 'color',
                   drop_types: frozenset = DROP_TYPES,
                   min_cards: int = MIN_CARDS,
                   include_sideboard: bool = False) -> pd.DataFrame:
    """One row per deck (deck_id, name, type, label, n_cards), skipping drop_types and decks under min_cards."""
    if label not in ('color', 'set'):
        raise ValueError(f"label must be 'color' or 'set', got {label!r}")
    rows = []
    for f in sorted((data_dir / 'decks').glob('*.json')):
        d = json.load(open(f, encoding='utf-8'))['data']
        if (d.get('type') or '') in drop_types:
            continue
        cards = (d.get('mainBoard') or []) + (d.get('commander') or [])
        if include_sideboard:
            cards = cards + (d.get('sideBoard') or [])
        names = {c['name'] for c in cards}
        if len(names) < min_cards:
            continue
        rows.append({
            'deck_id': f.stem,
            'name':    d.get('name', f.stem),
            'type':    d.get('type') or 'None',
            'label':   _color_identity_label(cards) if label == 'color'
                       else _set_label(d),
            'n_cards': len(names),
        })
    return pd.DataFrame(rows)


def load_mtg_bipartite(data_dir: Path = DATA_DIR,
                       label: str = 'color',
                       drop_types: frozenset = DROP_TYPES,
                       min_cards: int = MIN_CARDS,
                       include_sideboard: bool = False,
                       verbose: bool = True) -> Dict[str, Any]:
    """Decks as sets, cards as parts, labelled by color identity or set; same dict as load_data.build_snapshot."""
    decks = load_mtg_decks(data_dir, label=label, drop_types=drop_types,
                           min_cards=min_cards, include_sideboard=include_sideboard)
    deck_label = dict(zip(decks['deck_id'], decks['label']))
    deck_name  = dict(zip(decks['deck_id'], decks['name']))
    keep_decks = set(deck_label)

    rows = []
    incidence_full: Dict[str, set] = {}
    for f in sorted((data_dir / 'decks').glob('*.json')):
        if f.stem not in keep_decks:
            continue
        d = json.load(open(f, encoding='utf-8'))['data']
        cards = (d.get('mainBoard') or []) + (d.get('commander') or [])
        if include_sideboard:
            cards = cards + (d.get('sideBoard') or [])
        deck = f.stem
        for c in cards:
            card = c['name']
            if card not in incidence_full.setdefault(deck, set()):
                incidence_full[deck].add(card)
                rows.append((deck, card))

    gcc_decks, gcc_cards = largest_bipartite_cc(incidence_full)
    incidence = {s: incidence_full[s] for s in gcc_decks}

    set_list  = sorted(incidence.keys())
    part_list = sorted(gcc_cards)

    labels_present = sorted({deck_label[s] for s in set_list})
    label_to_id = {lab: i for i, lab in enumerate(labels_present)}
    themes_df = pd.DataFrame({
        'top_theme_id':   [label_to_id[l] for l in labels_present],
        'top_theme_name': labels_present,
    })

    sets_df = pd.DataFrame({
        'set_num':        set_list,
        'top_theme_id':   [label_to_id[deck_label[s]] for s in set_list],
        'top_theme_name': [deck_label[s] for s in set_list],
        'name':           [deck_name.get(s, s) for s in set_list],
    })
    set_theme_labels = get_set_theme_labels(set_list, sets_df)

    gcc_deck_set = set(set_list)
    sp = pd.DataFrame(
        [(s, c) for (s, c) in rows if s in gcc_deck_set],
        columns=['set_num', 'part_num'],
    ).drop_duplicates()
    sp['top_theme_id']   = sp['set_num'].map(lambda s: label_to_id[deck_label[s]])
    sp['top_theme_name'] = sp['set_num'].map(deck_label)
    set_parts_df = sp

    dom = (set_parts_df.groupby(['part_num', 'top_theme_id']).size()
           .reset_index(name='n'))
    idx = dom.groupby('part_num')['n'].idxmax()
    dom_map = dict(zip(dom.loc[idx, 'part_num'], dom.loc[idx, 'top_theme_id']))
    theme_labels = np.array([int(dom_map.get(p, -1)) for p in part_list], dtype=int)

    if verbose:
        n_edges = sum(len(ps) for ps in incidence.values())
        print(f"Loaded MTG bipartite graph (label={label}):")
        print(f"  Decks (sets):   {len(set_list)}")
        print(f"  Cards (parts):  {len(part_list)}")
        print(f"  Incidences:     {n_edges}")
        print(f"  Labels:         {len(labels_present)}")
        print(f"  Decks w/ label: {(set_theme_labels >= 0).mean():.1%}")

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
        'config': {'label': label, 'drop_types': sorted(drop_types),
                   'min_cards': min_cards, 'include_sideboard': include_sideboard,
                   'data_dir': str(data_dir)},
    }


if __name__ == '__main__':
    import time
    t0 = time.time()
    data = load_mtg_bipartite()
    print(f"  loaded in {time.time() - t0:.1f}s")
    sizes = [len(ps) for ps in data['incidence'].values()]
    print(f"  deck sizes: min={min(sizes)} max={max(sizes)} "
          f"mean={np.mean(sizes):.1f} median={np.median(sizes):.0f}")
    deg = data['set_parts_df'].groupby('part_num')['set_num'].nunique()
    print(f"  card degree: max={deg.max()} mean={deg.mean():.2f} "
          f">=2 decks: {(deg >= 2).sum()} ({(deg >= 2).mean():.1%})")
    print(f"  color-identity distribution (top 8):")
    print(data['sets_df']['top_theme_name'].value_counts().head(8))
