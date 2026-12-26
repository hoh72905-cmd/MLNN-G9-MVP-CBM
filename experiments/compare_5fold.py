"""Compare Block 3 variants against the MVP-CBM baseline on BUSI (paired over folds x seeds).

Usage: python experiments/compare_5fold.py [--folds 0 1 2 3 4] [--seeds 0 1 2] [--out FILE] [variant ...]
       (default variants: rescg4; called at the end of experiments/run_block3.sh)

Runs are read from checkpoint/busi/<variant>[_f<k>]_seed<s>/result.json (fold 2 has no _f
suffix) and experiments/logs/<same name>.log. Pairs = same fold and same seed as the baseline.

Metrics
  Test BMAC / ACC : test value at the epoch with the best val BMAC (paper protocol)
  Best val BMAC   : best val BMAC over the 100 epochs
  Last-10 val/test: mean BMAC of the last 10 epochs (no epoch selection)
"""
import argparse
import json
import os
import re
import sys
import warnings

import numpy as np
from scipy.stats import ttest_rel

warnings.filterwarnings('ignore')


def run_name(variant, fold, seed):
    return '%s_seed%d' % (variant, seed) if fold == 2 else '%s_f%d_seed%d' % (variant, fold, seed)


def last10(name, pattern):
    text = open('experiments/logs/%s.log' % name).read()
    vals = [float(x) for x in re.findall(pattern + r': ([\d.]+)', text)]
    return float(np.mean(vals[-10:])) if vals else np.nan


def load(variant, folds, seeds):
    """{metric: array [fold, seed]} (NaN where a run is missing)."""
    keys = ['test_BMAC', 'test_ACC', 'val_BMAC', 'last10_val', 'last10_test']
    out = {k: np.full((len(folds), len(seeds)), np.nan) for k in keys}
    for i, f in enumerate(folds):
        for j, s in enumerate(seeds):
            name = run_name(variant, f, s)
            path = 'checkpoint/busi/%s/result.json' % name
            if not os.path.exists(path):
                continue
            r = json.load(open(path))
            out['test_BMAC'][i, j], out['test_ACC'][i, j], out['val_BMAC'][i, j] = r['test_BMAC'], r['test_ACC'], r['val_BMAC']
            if os.path.exists('experiments/logs/%s.log' % name):
                out['last10_val'][i, j] = last10(name, r'val BMAC')
                out['last10_test'][i, j] = last10(name, r'\| test BMAC')
    return out


def ms(a):
    a = a[~np.isnan(a)]
    return '%6.2f ± %4.2f' % (a.mean(), a.std(ddof=1) if a.size > 1 else 0.0) if a.size else '      -       '


def paired(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    x, y = a[m], b[m]
    if x.size < 2:
        return '   -                     '
    d = x - y
    try:
        p = ttest_rel(x, y).pvalue
    except Exception:
        p = np.nan
    return '%+5.2f  %2d/%-2d  p=%.3f' % (d.mean(), (d > 0).sum(), d.size, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--out', default=None, help='also write the tables to this file')
    ap.add_argument('variants', nargs='*', default=['rescg4'])
    args = ap.parse_args()
    names = {'baseline': 'Baseline MVP-CBM', 'rescg': 'Res-CG v1', 'rescg4': 'Res-CG v4'}
    models = ['baseline'] + [v for v in args.variants if v != 'baseline']
    data = {v: load(v, args.folds, args.seeds) for v in models}
    base = data['baseline']
    n_runs = len(args.folds) * len(args.seeds)

    L = []
    L.append('BUSI, folds %s x seeds %s = %d paired runs per model' % (args.folds, args.seeds, n_runs))
    L.append('Test is read at the epoch with the best val BMAC. Δ = paired difference to the baseline')
    L.append('(same fold, same seed): mean Δ, wins / pairs, paired t-test p-value.')
    for v in models:
        done = int((~np.isnan(data[v]['test_BMAC'])).sum())
        if done < n_runs:
            L.append('WARNING: %s has %d/%d runs; missing runs are left out of its numbers.' % (v, done, n_runs))
    L.append('')
    L.append('1) TEST')
    L.append('  %-18s %-15s %-25s %-15s %-25s' % ('Model', 'Test BMAC', 'Δ BMAC  wins  p', 'Test ACC', 'Δ ACC  wins  p'))
    L.append('  ' + '-' * 100)
    for v in models:
        d = data[v]
        cmp_b = '   -' if v == 'baseline' else paired(d['test_BMAC'].ravel(), base['test_BMAC'].ravel())
        cmp_a = '   -' if v == 'baseline' else paired(d['test_ACC'].ravel(), base['test_ACC'].ravel())
        L.append('  %-18s %-15s %-25s %-15s %-25s' % (names.get(v, v), ms(d['test_BMAC'].ravel()), cmp_b,
                                                       ms(d['test_ACC'].ravel()), cmp_a))
    L.append('')
    L.append('2) VAL BMAC, and test BMAC without epoch selection')
    L.append('  %-18s %-15s %-25s %-15s %-25s %-15s %-25s' % ('Model', 'Best val', 'Δ  wins  p', 'Last-10 val',
                                                              'Δ  wins  p', 'Last-10 test', 'Δ  wins  p'))
    L.append('  ' + '-' * 140)
    for v in models:
        d, row = data[v], ['  %-18s' % names.get(v, v)]
        for k in ['val_BMAC', 'last10_val', 'last10_test']:
            row.append('%-15s %-25s' % (ms(d[k].ravel()), '   -' if v == 'baseline' else paired(d[k].ravel(), base[k].ravel())))
        L.append(' '.join(row))
    L.append('')
    L.append('3) TEST BMAC / ACC PER FOLD (mean over seeds)')
    L.append('  %-18s ' % 'Model' + ' '.join('%-15s' % ('fold %d' % f) for f in args.folds))
    for v in models:
        d = data[v]
        L.append('  %-18s ' % names.get(v, v) + ' '.join(
            '%-15s' % ('%.2f / %.2f' % (np.nanmean(d['test_BMAC'][i]), np.nanmean(d['test_ACC'][i]))
                       if not np.all(np.isnan(d['test_BMAC'][i])) else '-') for i in range(len(args.folds))))
    text = '\n'.join(L)
    print('\n' + text)
    if args.out:
        open(args.out, 'w').write(text + '\n')
        print('\n(tables written to %s)' % args.out)


if __name__ == '__main__':
    main()
