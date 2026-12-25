import sys
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT))
from utils.load_data import largest_bipartite_cc, get_set_theme_labels

DEFAULT_MIN_DF = 20
TOKEN_PATTERN  = r'[a-zA-Z]{2,}'


def _fetch(subset='all', subsample=None, seed=0):
    """Return (texts, targets, target_names) of 20 Newsgroups, optionally at most `subsample` docs per class."""
    from sklearn.datasets import fetch_20newsgroups
    d = fetch_20newsgroups(subset=subset, remove=('headers', 'footers', 'quotes'))
    texts = list(d.data)
    targets = np.asarray(d.target)
    names = list(d.target_names)
    if subsample is not None:
        rng = np.random.default_rng(seed)
        keep = []
        for t in range(len(names)):
            idx = np.where(targets == t)[0]
            take = idx if len(idx) <= subsample else rng.choice(idx, subsample, replace=False)
            keep.extend(take.tolist())
        keep = sorted(keep)
        texts = [texts[i] for i in keep]
        targets = targets[keep]
    return texts, targets, names


def load_newsgroups_bipartite(min_df: int = DEFAULT_MIN_DF,
                              subset: str = 'all',
                              subsample: Optional[int] = None,
                              seed: int = 0,
                              verbose: bool = True) -> Dict[str, Any]:
    """Documents as sets, words in >= min_df docs as parts, labelled by newsgroup; same dict as build_snapshot."""
    from sklearn.feature_extraction.text import CountVectorizer
    texts, targets, names = _fetch(subset=subset, subsample=subsample, seed=seed)

    cv = CountVectorizer(stop_words=None, min_df=min_df, max_df=1.0,
                         token_pattern=TOKEN_PATTERN, binary=True)
    X = cv.fit_transform(texts)
    vocab = cv.get_feature_names_out()

    Xc = X.tocoo()
    incidence_full: Dict[str, set] = {}
    doc_ids = [f'd{i}' for i in range(X.shape[0])]
    for i, j in zip(Xc.row, Xc.col):
        incidence_full.setdefault(doc_ids[i], set()).add(vocab[j])
    incidence_full = {d: w for d, w in incidence_full.items() if w}

    doc_topic = {f'd{i}': int(targets[i]) for i in range(len(targets))}

    gcc_docs, gcc_words = largest_bipartite_cc(incidence_full)
    incidence = {s: incidence_full[s] for s in gcc_docs}

    set_list  = sorted(incidence.keys())
    part_list = sorted(gcc_words)

    labels_present = sorted({doc_topic[s] for s in set_list})
    label_to_id = {lab: i for i, lab in enumerate(labels_present)}
    themes_df = pd.DataFrame({
        'top_theme_id':   [label_to_id[l] for l in labels_present],
        'top_theme_name': [names[l] for l in labels_present],
    })

    sets_df = pd.DataFrame({
        'set_num':        set_list,
        'top_theme_id':   [label_to_id[doc_topic[s]] for s in set_list],
        'top_theme_name': [names[doc_topic[s]] for s in set_list],
        'name':           set_list,
    })
    set_theme_labels = get_set_theme_labels(set_list, sets_df)

    rows = [(s, w) for s, ws in incidence.items() for w in ws]
    sp = pd.DataFrame(rows, columns=['set_num', 'part_num'])
    sp['top_theme_id']   = sp['set_num'].map(lambda s: label_to_id[doc_topic[s]])
    sp['top_theme_name'] = sp['set_num'].map(lambda s: names[doc_topic[s]])
    set_parts_df = sp

    dom = (set_parts_df.groupby(['part_num', 'top_theme_id']).size()
           .reset_index(name='n'))
    idx = dom.groupby('part_num')['n'].idxmax()
    dom_map = dict(zip(dom.loc[idx, 'part_num'], dom.loc[idx, 'top_theme_id']))
    theme_labels = np.array([int(dom_map.get(p, -1)) for p in part_list], dtype=int)

    if verbose:
        n_edges = sum(len(ws) for ws in incidence.values())
        print(f"Loaded 20NG bipartite graph (min_df={min_df}, subsample={subsample}):")
        print(f"  Documents (sets): {len(set_list)}")
        print(f"  Words (parts):    {len(part_list)}")
        print(f"  Incidences:       {n_edges}")
        print(f"  Topics:           {len(labels_present)}")
        print(f"  Docs w/ label:    {(set_theme_labels >= 0).mean():.1%}")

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
        'config': {'min_df': min_df, 'subset': subset, 'subsample': subsample,
                   'seed': seed},
    }


if __name__ == '__main__':
    import time
    t0 = time.time()
    data = load_newsgroups_bipartite()
    print(f"  loaded in {time.time() - t0:.1f}s")
    sizes = [len(ps) for ps in data['incidence'].values()]
    print(f"  doc sizes: min={min(sizes)} max={max(sizes)} "
          f"mean={np.mean(sizes):.1f} median={np.median(sizes):.0f}")
    deg = data['set_parts_df'].groupby('part_num')['set_num'].nunique()
    print(f"  word degree: max={deg.max()} mean={deg.mean():.2f}")
    print(f"  top words: {deg.sort_values(ascending=False).head(8).to_dict()}")
    print(data['sets_df']['top_theme_name'].value_counts().head())
