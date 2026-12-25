from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'plots' / 'output' / 'tables' / 'portfolio_table.tex'

SWEEPS = {
    'lego': ('core_removal/output/lego_core_removal_filtered_lwcc_barber_lv/results.csv', 'metric'),
    'mtg': ('mtg/output/mtg_core_removal_set_barber_lv/results.csv', 'ranker'),
    'newsgroups': ('newsgroups/output/ng_core_removal_barber_lv/results.csv', 'ranker'),
    'recipes': ('recipes/output/recipes_core_removal_barber_lv/results.csv', 'ranker'),
    'coauthorship': ('coauthorship/output/coauth_core_removal_barber_lv/results.csv', 'ranker'),
    'protein': ('protein/output/protein_core_removal_barber_lv/results.csv', 'ranker'),
}
NAMES = {'lego': 'LEGO', 'newsgroups': '20 Newsgroups', 'mtg': 'MTG',
         'recipes': 'Recipes', 'coauthorship': 'Co-authorship',
         'protein': 'Protein', 'corporate': 'Corporate'}
ORDER = ['lego', 'newsgroups', 'mtg', 'recipes', 'coauthorship', 'protein',
         'corporate']


def sweep_numbers(ds):
    """Return (baseline ARI, ARI change after removing the top 5% of parts by degree) for dataset ds."""
    if ds == 'corporate':
        c = pd.read_csv(ROOT / 'core_removal/output/qb_sweep/corporate.csv')
        base = float(c[c.ranker == 'baseline'].ARI.iloc[0])
        at5 = float(c[(c.ranker == 'degree') & (c.pct_removed == 5)].ARI.iloc[0])
        return base, at5 - base
    path, col = SWEEPS[ds]
    d = pd.read_csv(ROOT / path).rename(columns={col: 'ranker'})
    base = float(d[d.pct_removed == 0].ARI_U.mean())
    at5 = float(d[(d.pct_removed == 5) & (d.ranker == 'degree')].ARI_U.iloc[0])
    return base, at5 - base


def main():
    feat = pd.read_csv(ROOT / 'plots/output/benefit_features/features.csv').set_index('dataset')
    part = pd.read_csv(ROOT / 'plots/output/participation_labelfree/results.csv').set_index('dataset')

    lines = [
        '\\begin{table}[t]',
        '  \\centering\\small',
        '  \\begin{tabular}{lrrrrr}',
        '    \\toprule',
        '    Network & Baseline & $\\Delta$ARI & Core & Core & Bundle \\\\',
        '            & ARI      & @ 5\\%       & concentration & participation & size \\\\',
        '    \\midrule',
    ]
    for ds in ORDER:
        base, d5 = sweep_numbers(ds)
        lines.append(
            f"    {NAMES[ds]} & {base:.3f} & ${d5:+.3f}$ & "
            f"{feat.loc[ds, 'conc_top5']:.2f} & "
            f"{part.loc[ds, 'participation_labelfree']:.2f} & "
            f"{feat.loc[ds, 'bundle_median']:.0f} \\\\")
        if ds == 'mtg':
            lines.append('    \\midrule')
    lines += [
        '    \\bottomrule',
        '  \\end{tabular}',
        '  \\caption{Removal outcome and structural properties of the seven',
        '  networks, ordered by outcome (the three networks where removal helps',
        '  above the rule). $\\Delta$ARI is the change at the fixed 5\\% removal',
        '  fraction under the degree score. Core concentration is the share of',
        '  edges on the top 5\\% of items by degree; core participation is the',
        '  label-free participation of that core over the detector\'s baseline',
        '  communities; bundle size is the median number of items per container.}',
        '  \\label{tab:portfolio}',
        '\\end{table}',
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(lines) + '\n')
    print(f'saved {OUT}')
    print('\n'.join(lines[6:15]))


if __name__ == '__main__':
    main()
