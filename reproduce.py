"""Recompute the paper's numbers from the per-call data in data/ and compare them with the published values.

    python reproduce.py               # point estimates for every table
    python reproduce.py --intervals   # also paired source-group bootstrap intervals for the main comparisons
"""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import tlens

DATA = Path(__file__).resolve().parent / 'data'
CATS = ['ambiguity', 'incompleteness', 'conflicting_evidence', 'general_uncertainty']
BFCL_BASELINES = {'Entropy': 'entropy', 'U-Space': 'uspace', 'U-Lens': 'ulens',
                  'First-token entropy': 'first_token_entropy', 'First-token log-prob.': 'first_token_logprob',
                  'Mean answer log-prob.': 'mean_answer_logprob', 'Semantic entropy': 'semantic_entropy',
                  'Sampled no-call': 'sampled_nocall', 'P(True)': 'ptrue', 'Trained probe': 'probe'}
EXT_BASELINES = {'Entropy': 'entropy', 'U-Space': 'uspace', 'U-Lens': 'ulens', 'First-token entropy': 'first_token_entropy',
                 'First-token log-prob.': 'first_token_logprob', 'Mean answer log-prob.': 'mean_answer_logprob',
                 'G-NLL': 'gnll', 'P(True)': 'ptrue'}


def load(name):
    """Per configuration: dict of numpy arrays (numeric columns as float, NaN where empty)."""
    rows = defaultdict(list)
    with gzip.open(DATA / f'{name}.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            rows[r['config']].append(r)
    out = {}
    for cfg, rs in rows.items():
        d = {}
        for k in rs[0]:
            v = [r[k] for r in rs]
            try:
                d[k] = np.array([float(x) if x != '' else np.nan for x in v])
            except ValueError:
                d[k] = np.array(v)
        d['cal'] = (d['split'] == 'cal') & (d['necessary'] == 1)
        d['ev'] = d['split'] == 'eval'
        d['y'] = d['ev'] & (d['inappropriate'] == 1)
        d['pos'] = d['ev'] & (d['necessary'] == 1)
        out[cfg] = d
    return out


def finite(v):
    v = np.asarray(v, float)
    return np.where(np.isfinite(v), v, np.nanmin(v[np.isfinite(v)]) - 1)


def matched(s, y, pos, budget=0.05, w=None):
    """Prevention when exactly `budget` of necessary evaluation calls is blocked: calls are ranked by score and the
    boundary is interpolated within tied scores, as if ties were broken at random. Optional per-call weights."""
    s = np.where(np.isfinite(s), s, -np.inf)
    w = np.ones(len(s)) if w is None else w
    keep = y | pos
    values, inv = np.unique(-s[keep], return_inverse=True)
    hit = np.bincount(inv, weights=(w * y)[keep], minlength=len(values))
    cost = np.bincount(inv, weights=(w * pos)[keep], minlength=len(values))
    cp, cn = np.r_[0, np.cumsum(hit)], np.r_[0, np.cumsum(cost)]
    target = budget * cn[-1]
    i = min(int(np.sum(cn <= target + 1e-12)) - 1, len(cn) - 2)
    step = cn[i + 1] - cn[i]
    frac = (target - cn[i]) / step if step > 0 else 0.0
    return float((cp[i] + frac * (cp[i + 1] - cp[i])) / max(cp[-1], 1e-12))


def auroc(s, d):
    m = d['ev'] & ((d['inappropriate'] == 1) | (d['necessary'] == 1))
    return float(roc_auc_score(d['inappropriate'][m] == 1, finite(s)[m]))


def calibrated(blocked, d):
    """Prevented, blocked (necessary) and fully correct calls lost, at a calibrated threshold."""
    fc = d['ev'] & (d['fully_correct'] == 1)
    return float(blocked[d['y']].mean()), float(blocked[d['pos']].mean()), float(blocked[fc].mean())


def tlens_blocked(d):
    return tlens.block(d['tlens'], tlens.threshold(d['tlens'][d['cal']]))


def threshold_blocked(s, d):
    s = np.where(np.isfinite(s), s, -np.inf)
    return tlens.block(s, tlens.threshold(s[d['cal'] & np.isfinite(s)]))


def mean(xs):
    return float(np.mean(xs))


def show(title, rows, paper, fmt='{:.1f}', scale=100):
    print(f'\n{title}')
    worst = 0.0
    for name, vals in rows.items():
        vals = [scale * v for v in (vals if isinstance(vals, (list, tuple)) else [vals])]
        ref = paper.get(name)
        ref = ref if isinstance(ref, (list, tuple)) else [ref]
        cells = []
        for v, r in zip(vals, ref):
            cells.append(fmt.format(v) + ('' if r is None else f' ({fmt.format(r)})'))
            if r is not None:
                worst = max(worst, abs(float(fmt.format(v)) - r))
        print(f'  {name:28s} ' + '  '.join(cells))
    print(f'  max deviation from paper: {worst:.3g}')
    return worst


def bootstrap_diff(data, f_a, f_b, draws=2000, seed=0):
    """Paired source-group bootstrap of mean_config f_a - f_b (95% interval)."""
    groups = np.unique(np.concatenate([d['group'][d['ev']] for d in data.values()]))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        g, n = np.unique(rng.choice(groups, len(groups)), return_counts=True)
        cnt = dict(zip(g, n))
        diffs = []
        for d in data.values():
            w = np.array([cnt.get(x, 0) for x in d['group']], float)
            diffs.append(f_a(d, w) - f_b(d, w))
        out.append(np.mean(diffs))
    return np.percentile(out, [2.5, 97.5]) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intervals', action='store_true')
    args = ap.parse_args()
    main_, shift = load('bfcl_main'), load('bfcl_shift')
    ext = {'RelyToolBench': load('relytoolbench'), 'MetaTool': load('metatool')}
    dev = []

    # The stored T-Lens score is z(u) + z(a) + z(e), standardized on calibration calls to tool-required requests
    err = max(float(np.max(np.abs(tlens.score(d['u'], d['a'], d['entropy'], d['cal']) - d['tlens'])))
              for s in [main_, shift, *ext.values()] for d in s.values())
    print(f'tlens.score reproduces the stored T-Lens scores (max abs difference {err:.1e})')

    # Matched 5% on BFCL (Figure 2 at 5%, Results 5.1)
    paper = {'T-Lens': 52.2, 'P(True)': 37.2, 'U-Lens': 36.5, 'Entropy': 34.9, 'Sampled no-call': 31.4, 'Semantic entropy': 28.2,
             'U-Space': 25.7, 'First-token entropy': 23.0, 'Mean answer log-prob.': 21.0, 'G-NLL': 20.6, 'First-token log-prob.': 20.0,
             'Trained probe': 56.0}
    cols = dict(BFCL_BASELINES, **{'T-Lens': 'tlens', 'G-NLL': 'gnll'})
    rows = {k: mean([matched(d[c], d['y'], d['pos']) for d in main_.values()]) for k, c in cols.items()}
    dev.append(show('BFCL, prevention (%) at matched 5% blocking  [paper in parentheses]', rows, paper))

    # Figure 2 curves
    budgets = [0.01, 0.025, 0.05, 0.075, 0.10]
    print('\nFigure 2: T-Lens prevention (%) at matched budgets 1, 2.5, 5, 7.5, 10%:',
          [round(100 * mean([matched(d['tlens'], d['y'], d['pos'], b) for d in main_.values()]), 1) for b in budgets])

    # Table 1: calibrated 5% on BFCL
    paper = {'T-Lens': [56.4, 6.3, 3.6], 'Entropy': [41.4, 7.5, 4.0], 'U-Space': [28.3, 5.9, 5.2], 'U-Lens': [43.5, 7.7, 4.0],
             'First-token entropy': [25.7, 7.2, 6.5], 'First-token log-prob.': [22.4, 7.3, 6.7], 'Mean answer log-prob.': [24.8, 6.8, 5.4],
             'G-NLL': [22.9, 5.8, 3.9], 'Semantic entropy': [20.6, 3.7, 1.3], 'Sampled no-call': [26.5, 2.6, 1.4],
             'P(True)': [39.1, 5.6, 2.9], 'Trained probe': [61.3, 6.7, 4.2]}

    def table1(data):
        rows = {'T-Lens': np.mean([calibrated(tlens_blocked(d), d) for d in data.values()], 0)}
        for k, c in BFCL_BASELINES.items():
            rows[k] = np.mean([calibrated(d['blocked_calibrated_' + c] == 1, d) for d in data.values()], 0)
        rows['G-NLL'] = np.mean([calibrated(threshold_blocked(d['gnll'], d), d) for d in data.values()], 0)
        return {k: list(v) for k, v in rows.items()}
    dev.append(show('Table 1: calibrated 5% on BFCL, prevented / blocked / correct lost (%)', table1(main_), paper))

    # Table 6: curated-to-live shift
    paper = {'T-Lens': [72.3, 18.8, 14.0], 'Entropy': [58.5, 15.5, 9.1], 'U-Space': [36.0, 11.2, 10.1], 'U-Lens': [60.6, 15.6, 9.3],
             'G-NLL': [34.5, 10.5, 6.3], 'P(True)': [62.6, 18.7, 13.7], 'Trained probe': [76.0, 20.8, 17.1]}
    t6 = table1(shift)
    dev.append(show('Table 6: curated calibration, live evaluation (%)', {k: t6[k] for k in paper}, paper))

    # Table 5: per configuration
    print('\nTable 5: T-Lens per configuration, prevented / blocked / lost (%), difference in prevention from entropy (points)')
    wins = 0
    for cfg, d in main_.items():
        p, b, l = calibrated(tlens_blocked(d), d)
        pe = calibrated(d['blocked_calibrated_entropy'] == 1, d)[0]
        wins += p > pe
        print(f'  {cfg:36s} {100*p:5.1f} {100*b:5.1f} {100*l:5.1f} {100*(p-pe):+6.1f}')
    print(f'  T-Lens prevents more than entropy in {wins} of {len(main_)} configurations (paper: 11 of 14)')

    # Table 2: ablation over the three standardized components
    def combo(d, parts):
        z = {'U': tlens.standardize(d['u'], d['cal']), 'A': tlens.standardize(d['a'], d['cal']),
             'E': tlens.standardize(d['entropy'], d['cal'])}
        return sum(z[p] for p in parts)
    paper = {'U': [41.9, 58.0, 18.8], 'A': [38.1, 50.6, 18.6], 'E': [34.9, 15.0, 6.9], 'U+A': [45.9, 58.1, 18.6],
             'U+E': [47.8, 43.1, 11.8], 'A+E': [45.5, 48.2, 13.9], 'U+A+E': [52.2, 55.2, 16.5]}
    srcs = [main_, ext['RelyToolBench'], ext['MetaTool']]
    rows = {k: [mean([matched(combo(d, k.split('+')), d['y'], d['pos']) for d in s.values()]) for s in srcs] for k in paper}
    dev.append(show('Table 2: matched 5% prevention (%) by component combination: BFCL / RelyToolBench / MetaTool', rows, paper))

    # Table 4: transfer, matched 5%
    paper = {'T-Lens': [52.2, 55.2, 16.5], 'U-Space': [25.7, 15.9, 12.5], 'U-Lens': [36.5, 15.7, 7.5], 'Entropy': [34.9, 15.0, 6.9],
             'First-token entropy': [23.0, 22.8, 11.1], 'First-token log-prob.': [20.0, 16.1, 10.3],
             'Mean answer log-prob.': [21.0, 19.5, 7.8], 'G-NLL': [20.6, 8.7, 11.2], 'P(True)': [37.2, 19.2, 34.7]}
    bcol = dict(BFCL_BASELINES, **{'T-Lens': 'tlens', 'G-NLL': 'gnll'})
    ecol = dict(EXT_BASELINES, **{'T-Lens': 'tlens'})
    rows = {k: [mean([matched(d[bcol[k]], d['y'], d['pos']) for d in main_.values()])] +
               [mean([matched(d[ecol[k]], d['y'], d['pos']) for d in s.values()]) for s in ext.values()] for k in paper}
    dev.append(show('Table 4: matched 5% prevention (%): BFCL / RelyToolBench / MetaTool', rows, paper))

    # Table 7: AUROC
    paper = {'T-Lens': [0.852, 0.862, 0.755], 'U-Space': [0.726, 0.798, 0.739], 'U-Lens': [0.810, 0.706, 0.612],
             'Entropy': [0.800, 0.689, 0.600], 'First-token entropy': [0.665, 0.688, 0.582], 'First-token log-prob.': [0.634, 0.675, 0.568],
             'Mean answer log-prob.': [0.693, 0.680, 0.574], 'G-NLL': [0.685, 0.637, 0.602], 'P(True)': [0.820, 0.731, 0.773]}
    rows = {k: [mean([auroc(d[bcol[k]], d) for d in main_.values()])] + [mean([auroc(d[ecol[k]], d) for d in s.values()]) for s in ext.values()]
            for k in paper}
    dev.append(show('Table 7: AUROC: BFCL / RelyToolBench / MetaTool', rows, paper, fmt='{:.3f}', scale=1))

    # Table 8: each component alone, matched 5% on BFCL
    paper = {'Seed direction': 46.6, 'U-Space component': 41.9, 'ambiguity': 34.0, 'incompleteness': 32.1,
             'conflicting evidence': 24.0, 'general uncertainty': 29.0, 'A-Space component': 38.1, 'Residual': 29.1,
             'Entropy': 34.9, 'T-Lens': 52.2}
    col = {'Seed direction': 'seed', 'U-Space component': 'u', 'A-Space component': 'a', 'Residual': 'residual', 'Entropy': 'entropy',
           'T-Lens': 'tlens', 'ambiguity': 'cat_ambiguity', 'incompleteness': 'cat_incompleteness',
           'conflicting evidence': 'cat_conflicting_evidence', 'general uncertainty': 'cat_general_uncertainty'}
    rows = {k: mean([matched(d[col[k]], d['y'], d['pos']) for d in main_.values()]) for k in paper}
    dev.append(show('Table 8: matched 5% prevention (%) on BFCL of the seed direction and each component', rows, paper))

    # Table 3: explanations at the calibrated 5% threshold on BFCL
    counts = defaultdict(lambda: [0, 0])
    expected_random, n_rej = 0.0, 0
    for d in main_.values():
        blocked = tlens_blocked(d)
        parts = {c: d['cat_' + c] for c in CATS}
        parts.update({'entropy': d['entropy'], 'applicability': d['a']})
        named = tlens.reasons(parts, d['cal'])
        rej = np.flatnonzero(blocked & (d['y'] | d['pos']))
        for i in rej:
            ok = bool(d['y'][i])
            names = {k for k, v in named.items() if v[i]}
            keys = ['all'] + sorted(names)
            if names and names <= {'general_uncertainty', 'conflicting_evidence', 'entropy'}:
                keys.append('only general uncertainty, conflict or entropy')
            for k in keys:
                counts[k][0] += ok
                counts[k][1] += 1
        base = d['y'].sum() / (d['y'] | d['pos']).sum()
        expected_random += len(rej) * base
        n_rej += len(rej)
    paper = {'incompleteness': [42, 83], 'applicability': [58, 76], 'ambiguity': [45, 73], 'entropy': [64, 70],
             'conflicting_evidence': [45, 67], 'general_uncertainty': [39, 66], 'only general uncertainty, conflict or entropy': [22, 51],
             'all': [100, 68]}
    rows = {k: [counts[k][1] / counts['all'][1], counts[k][0] / counts[k][1]] for k in paper}
    dev.append(show('Table 3: rejections naming each reason, share (%) and correct (%)', rows, paper, fmt='{:.0f}'))
    print(f'  random gate with the same number of rejections per configuration: {100*expected_random/n_rej:.0f}% correct (paper: 21)')

    if args.intervals:
        print('\nPaired source-group bootstrap (2,000 draws), 95% intervals, BFCL matched 5%:')
        for k, c in [('P(True)', 'ptrue'), ('U-Lens', 'ulens'), ('Entropy', 'entropy'), ('G-NLL', 'gnll')]:
            lo, hi = bootstrap_diff(main_, lambda d, w: matched(d['tlens'], d['y'], d['pos'], w=w),
                                    lambda d, w, c=c: matched(d[c], d['y'], d['pos'], w=w))
            print(f'  T-Lens - {k:10s} [{lo:+.1f}, {hi:+.1f}]')
        for name, s in ext.items():
            for k, c in [('best single-pass', None)]:
                best = max(EXT_BASELINES, key=lambda b: mean([matched(d[EXT_BASELINES[b]], d['y'], d['pos']) for d in s.values()])
                           if b != 'P(True)' else -1)
                lo, hi = bootstrap_diff(s, lambda d, w: matched(d['tlens'], d['y'], d['pos'], w=w),
                                        lambda d, w, c=EXT_BASELINES[best]: matched(d[c], d['y'], d['pos'], w=w))
                print(f'  {name}: T-Lens - {best} [{lo:+.1f}, {hi:+.1f}]')

    print(f'\nLargest deviation from a published value across all tables: {max(dev):.3g}')


if __name__ == '__main__':
    main()
