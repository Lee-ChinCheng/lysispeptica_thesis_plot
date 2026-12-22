#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Print any supplementary table of the reviewer-requested analyses as a
GitHub-flavoured Markdown table, so that the tables shown in README.md are
regenerated from the committed analysis output rather than retyped.

    python ablation/print_tables.py            # every table
    python ablation/print_tables.py S6         # one table
    python ablation/print_tables.py S4A S4B    # several
    python ablation/print_tables.py --caption S7
    python ablation/print_tables.py --check    # verify against the supplementary

Sources
    S4A S4B   test_set/mosaic_results.json          (test_set/mosaic_eval.py)
    S5A S5B   test_set/homology/homology_results.json
                                                 (test_set/homology/homology_eval.py)
    S6 S7 S8  ablation/tierA_results.json           (ablation/tierA_ablation.py)

Every cell is a performance number; no peptide sequence is read or printed.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supp_content as sc          # noqa: E402  (ablation tables + captions)
import table_from_json as tj       # noqa: E402  (S4/S5 rebuilt from JSON)

ORDER = ['S4A', 'S4B', 'S5A', 'S5B', 'S6', 'S7', 'S8']

# caption for each table, taken from the supplementary document itself
_S4 = sc.TABLE_S4_CAP.split('(B)')
_S5 = sc.TABLE_S5_CAP.split('(B)')
CAPTION = {
    'S4A': sc.TABLE_S4A['cap'],
    'S4B': sc.TABLE_S4B['cap'],
    'S5A': sc.TABLE_S5A['cap'],
    'S5B': sc.TABLE_S5B['cap'],
    'S6':  sc.TABLE_S6['cap'],
    'S7':  sc.TABLE_S7['cap'],
    'S8':  sc.TABLE_S8['cap'],
}
ROWS = {
    'S4A': tj.table_S4A, 'S4B': tj.table_S4B,
    'S5A': tj.table_S5A, 'S5B': tj.table_S5B,
    'S6': lambda: sc.TABLE_S6['rows'],
    'S7': lambda: sc.TABLE_S7['rows'],
    'S8': lambda: sc.TABLE_S8['rows'],
}


def md(rows, sub=True):
    """Render rows[0] as the header and the rest as the body.

    A row whose first cell is filled and whose remaining cells are all empty is
    a section heading inside the table (e.g. 'Test Set 1'); it is emitted as a
    bold full-width row so the Markdown table keeps a constant column count.
    """
    ncol = max(len(r) for r in rows)
    out = []

    def cell(t):
        t = t.replace('|', '\\|').strip()
        if not t:
            return ''
        return '<sub>%s</sub>' % t if sub else t

    def line(cells):
        cells = list(cells)
        cells += [''] * (ncol - len(cells))
        return '| ' + ' | '.join(cells) + ' |'

    out.append(line([cell(c) for c in rows[0]]))
    out.append('|' + '---|' * ncol)
    for r in rows[1:]:
        filled = [i for i, c in enumerate(r) if c.strip()]
        if filled == [0]:
            head = r[0].replace('|', '\\|').strip()
            out.append(line(['**%s**' % head]))
        else:
            out.append(line([cell(c) for c in r]))
    return '\n'.join(out)


def main(argv):
    sub, caption, check = True, False, False
    names = []
    for a in argv:
        if a == '--no-sub':
            sub = False
        elif a == '--caption':
            caption = True
        elif a == '--check':
            check = True
        elif a.upper().lstrip('TABLE_') in ORDER:
            names.append(a.upper().lstrip('TABLE_'))
        else:
            sys.exit('unknown argument %r (expected one of %s or a flag)'
                     % (a, ', '.join(ORDER)))
    if check:
        return 1 if tj.verify() else 0
    for i, n in enumerate(names or ORDER):
        if i:
            print()
        if caption or not names:
            print('### Supplementary Table %s\n' % n.replace('S4A', 'S4 (A)')
                  .replace('S4B', 'S4 (B)').replace('S5A', 'S5 (A)')
                  .replace('S5B', 'S5 (B)'))
            print(CAPTION[n] + '\n')
        print(md(ROWS[n](), sub=sub))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
