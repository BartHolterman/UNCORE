import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(ROOT))
from core_removal.pipelines.characterize_core import load

OUT = ROOT / 'core_removal' / 'output' / 'sbm_export'


def export(dataset):
    """Save the set-part edge list (set idx, part idx) and set labels to sbm_export/<dataset>.npz."""
    data, _ = load(dataset, exclude_nonbuilding=(dataset == 'lego'))
    inc, set_list, part_list = data['incidence'], data['set_list'], data['part_list']
    labels = np.asarray(data['set_theme_labels'], dtype=np.int64)
    s2i = {s: i for i, s in enumerate(set_list)}
    p2i = {p: j for j, p in enumerate(part_list)}
    rows = []
    for s, parts in inc.items():
        si = s2i[s]
        for p in parts:
            rows.append((si, p2i[p]))
    edges = np.asarray(rows, dtype=np.int32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'{dataset}.npz', edges=edges, n_sets=len(set_list),
             n_parts=len(part_list), set_labels=labels.astype(np.int32))
    print(f"{dataset}: sets={len(set_list):,} parts={len(part_list):,} edges={len(edges):,} "
          f"-> {OUT / (dataset + '.npz')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='lego,recipes,corporate')
    args = ap.parse_args()
    for ds in [d.strip() for d in args.datasets.split(',')]:
        export(ds)


if __name__ == '__main__':
    main()
