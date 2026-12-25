from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / 'dashboard/output/parts_rankers_filtered.csv'
OUT = ROOT / 'plots' / 'output' / 'tables' / 'removed_parts_table.tex'
RANKERS = [('degree', 'Degree'), ('k_shell', '$k$-shell'),
           ('peer_ratio', 'Peer ratio'), ('nestedness', 'Nestedness'),
           ('betweenness', 'Betweenness'), ('theme_spread', 'Label spread'),
           ('theme_entropy', 'Label entropy')]
MAXLEN = 26


def short(name):
    """Truncate a part name to MAXLEN characters and escape it for LaTeX."""
    if len(name) > MAXLEN:
        name = name[:MAXLEN].rstrip() + '\\dots'
    return (name.replace(' x ', '$\\times$')
                .replace('&', '\\&').replace('#', '\\#'))


def main():
    d = pd.read_csv(CSV)
    cols = {}
    for key, _ in RANKERS:
        s = d.sort_values(key, ascending=False).head(10)
        cols[key] = [f"{short(r['name'])} ({int(r['degree'])})"
                     for _, r in s.iterrows()]

    top = d.sort_values('degree', ascending=False).head(10)
    a = [
        '\\begin{table}[t]',
        '  \\centering\\small',
        '  \\caption{The ten highest-degree parts of the filtered LEGO network:',
        '  the head of the removal set. Themes counts the distinct themes',
        '  (of 130) whose sets contain the part.}',
        '  \\label{tab:removed-parts}',
        '  \\begin{tabular}{rlrr}',
        '    \\toprule',
        '    & Part & Sets & Themes \\\\',
        '    \\midrule',
    ]
    for i, (_, r) in enumerate(top.iterrows(), 1):
        a.append(f"    {i} & {short(r['name'])} & {int(r['degree'])} & "
                 f"{int(r['theme_spread'])} \\\\")
    a += ['    \\bottomrule', '  \\end{tabular}', '\\end{table}']
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(a) + '\n')
    print(f'saved {OUT}')

    b = [
        '\\begin{table}[t]',
        '  \\centering\\small',
        '  \\caption{The three highest-ranked parts per core score, with each',
        "  part's degree in brackets. The $k$-shell entries are members of its",
        '  maximal shell, a 311-part tie class with no internal order.}',
        '  \\label{tab:removed-parts-perranker}',
        '  \\begin{tabular}{llll}',
        '    \\toprule',
        '    Score & 1 & 2 & 3 \\\\',
        '    \\midrule',
    ]
    for key, lab in RANKERS:
        b.append(f"    {lab} & " + ' & '.join(cols[key][:3]) + ' \\\\')
    b += ['    \\bottomrule', '  \\end{tabular}', '\\end{table}']
    OUT_B = OUT.with_name('removed_parts_perranker_table.tex')
    OUT_B.write_text('\n'.join(b) + '\n')
    print(f'saved {OUT_B}')


if __name__ == '__main__':
    main()
