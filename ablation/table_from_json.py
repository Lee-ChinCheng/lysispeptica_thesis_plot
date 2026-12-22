# -*- coding: utf-8 -*-
"""Rebuild Supplementary Tables S4 and S5 directly from the result JSON files,
so that every table printed in the README can be regenerated from the committed
analysis output instead of being transcribed by hand.

  Table S4 (A)(B) <- test_set/mosaic_results.json        (test_set/mosaic_eval.py)
  Table S5 (A)(B) <- test_set/homology/homology_results.json
                                                         (test_set/homology/homology_eval.py)

Only Test Set 1 metrics are involved; no sequence of any kind is read or
emitted by this module.

verify() re-checks every generated cell against the literal rows kept in
supp_content.py -- i.e. against the text that was actually typeset into
thesis/supplementary_1124_v4_free_revised.docx -- so a divergence can never slip into the
README unnoticed.  Run `python ablation/table_from_json.py` for that check.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASH, MINUS = '\u2013', '\u2212'

_M = json.load(open(f'{ROOT}/test_set/mosaic_results.json'))
_H = json.load(open(f'{ROOT}/test_set/homology/homology_results.json'))

ENS = 'pred_prob_ensemble'
MODELS = ['pred_prob_model1', 'pred_prob_model2', 'pred_prob_model3', 'pred_prob_model4']

# Prose labels for the subgroup codes.  The concentration bounds are the
# quantile cuts of the training distribution reported in Section 2.1; the codes
# themselves carry no numbers, so the mapping lives here.
SUBLABEL = {
    'F1_0':       '0 training analogs',
    'F2_1-4':     '1' + DASH + '4 training analogs',
    'F3_5-12':    '5' + DASH + '12 training analogs',
    'F4_ge13':    '13 or more training analogs',
    'C1_low':     'C1, below 60.2 \u00b5g/mL',
    'C2_midlow':  'C2, 60.2' + DASH + '120.1 \u00b5g/mL',
    'C3_midhigh': 'C3, 120.1' + DASH + '180.1 \u00b5g/mL',
    'C4_high':    'C4, 180.1 \u00b5g/mL and above',
    'L1_10-22':   '10' + DASH + '22 aa',
    'L2_23-49':   '23' + DASH + '49 aa',
}
STRATLABEL = {
    'Similarity-cluster size (training analogs)': 'Similarity-cluster size',
    'Concentration level': 'Concentration level',
    'Sequence length': 'Sequence length',
}
BANDLABEL = {
    '>=90%':  '90% and above',
    '80-90%': '80' + DASH + '90%',
    '70-80%': '70' + DASH + '80%',
    '<70%':   'below 70%',
}
EXCLLABEL = {
    'all':        'All of Test Set 1',
    'excl >=90%': 'Excluding analogs at 90% and above',
    'excl >=80%': 'Excluding analogs at 80% and above',
    'excl >=70%': 'Excluding analogs at 70% and above',
}


def _f(x):
    """3-decimal fixed point, with a real minus sign."""
    return ('%.3f' % x).replace('-', MINUS)


def _ci(lo, hi):
    return '[' + _f(lo) + ', ' + _f(hi) + ']'


def table_S4A():
    """(A) Per-subgroup MCC of the ensemble, with 95% bootstrap CIs."""
    o = _M['overall'][ENS]
    rows = [['Stratification', 'Subgroup', 'number', 'pos/neg', 'MCC', '95% CI',
             'Balanced accuracy'],
            ['Overall', 'Test Set 1 (all samples)', '173', '82/91',
             _f(o['mcc']), _ci(*o['ci']), _f(o['bacc'])]]
    for st in _M['strats']:
        head, tail = set(st['head']), set(st['tail'])
        first = True
        for g in st['subgroups']:
            mark = ' (H)' if g['subgroup'] in head else (' (T)' if g['subgroup'] in tail else '')
            e = g[ENS]
            rows.append([STRATLABEL[st['name']] if first else '',
                         SUBLABEL[g['subgroup']] + mark,
                         str(g['n']), '%d/%d' % (g['pos'], g['neg']),
                         _f(e['mcc']), _ci(*g['ci_ensemble']), _f(e['bacc'])])
            first = False
        s = st['summary'][ENS]
        rows.append(['', 'Summary',
                     'Avg-MCC %s | Worst-MCC %s | Gap %s | Jain %s'
                     % (_f(s['avg']), _f(s['worst']), _f(s['gap']), _f(s['jain'])),
                     '', '', '', ''])
    return rows


def table_S4B():
    """(B) Jain's fairness index per model, plus each model's aggregate MCC."""
    cols = [ENS] + MODELS
    rows = [['Stratification', 'Ensemble', 'Model 1', 'Model 2', 'Model 3', 'Model 4']]
    for st in _M['strats']:
        rows.append([STRATLABEL[st['name']]] + [_f(st['summary'][c]['jain']) for c in cols])
    rows.append(['Overall MCC (all 173 samples)']
                + [_f(_M['overall'][c]['mcc']) for c in cols])
    return rows


def table_S5A():
    """(A) Test Set 1 split by highest CD-HIT-2D identity to the training set."""
    rows = [['Highest identity to training set', '#', 'pos/neg', 'MCC', '95% CI',
             'Balanced accuracy', 'AUROC']]
    for r in _H['panelA_by_band']:
        rows.append([BANDLABEL[r['subset']], str(r['n']), '%d/%d' % (r['pos'], r['neg']),
                     _f(r['mcc']), _ci(*r['ci']), _f(r['bacc']), _f(r['auroc'])])
    return rows


def table_S5B():
    """(B) The same metrics after cumulatively excluding close analogs."""
    rows = [['Subset of Test Set 1', '#', 'Accuracy', 'MCC', '95% CI', 'AUROC']]
    for r in _H['panelB_cumulative_exclusion']:
        rows.append([EXCLLABEL[r['subset']], str(r['n']), _f(r['acc']), _f(r['mcc']),
                     _ci(*r['ci']), _f(r['auroc'])])
    # Test Set 2 is quoted from the published main-text table, not recomputed here.
    rows.append(['Test Set 2 (independent wet-lab)', '126', '0.75', '0.40',
                 'not computed', '0.82'])
    return rows


TABLES = {'S4A': table_S4A, 'S4B': table_S4B, 'S5A': table_S5A, 'S5B': table_S5B}


def verify(quiet=False):
    """Compare every generated cell with the rows typeset in the supplementary."""
    import supp_content as sc
    bad = []
    for key in ('S4A', 'S4B', 'S5A', 'S5B'):
        gen = TABLES[key]()
        ref = getattr(sc, 'TABLE_' + key)['rows']
        if len(gen) != len(ref):
            bad.append((key, 'row count', len(gen), len(ref)))
            continue
        for i, (g, r) in enumerate(zip(gen, ref)):
            for j, (a, b) in enumerate(zip(g, r)):
                # the typeset tables carry the subgroup label and its H/T mark in
                # one cell and drop empty trailing cells, so compare on text only
                if a.strip() != b.strip():
                    bad.append((key, 'r%d c%d' % (i, j), a, b))
    if not quiet:
        print('table_from_json vs supplementary text:',
              'PASS' if not bad else 'MISMATCH (%d cells)' % len(bad))
        for b in bad:
            print('   %-4s %-8s generated=%r  supplementary=%r' % b)
    return bad


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    verify()
