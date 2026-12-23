#!/usr/bin/env python3
"""Summarise diag_agreed.py outputs: python diag_summary.py <diag json> [<diag json> ...]  (analysis only)."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))


def thesis_fg(rows):
    """Per-frame F (as limu_metrics.metrics()['thesis_fg']): mean P and mean R over frames with foreground."""
    fg = [r for r in rows if r[3]]
    Pf = [r[0] / (r[0] + r[1]) for r in fg if r[0] + r[1] > 0]
    Rf = [r[0] / (r[0] + r[2]) for r in fg if r[0] + r[2] > 0]
    P, R = (np.mean(Pf) if Pf else 0.0), (np.mean(Rf) if Rf else 0.0)
    return 2 * P * R / (P + R) if P + R > 0 else 0.0

SETS = ['C1', 'C2', 'C3', 'C3w', 'C4', 'C5', 'ABG', 'C6', 'AFG']
SHOW = ['MLP', 'oracle', 'MLP+C1', 'MLP+C2', 'MLP+C3', 'MLP+C3w', 'MLP+C4', 'MLP+C5', 'MLP+ABG', 'MLP+C6', 'MLP+AFG',
        'oracle+C5', 'oracle+ABG', 'oracle+ABG+AFG']


def auc(s, y):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.all() or (~y).all():
        return float('nan')
    r = np.argsort(np.argsort(s, kind='mergesort'), kind='mergesort') + 1.0
    # average ranks for ties
    _, inv, c = np.unique(s, return_inverse=True, return_counts=True)
    cs = np.cumsum(c); avg = cs - (c - 1) / 2.0; r = avg[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def F_seq(rows, wf):
    rows = [tuple(r) for r in rows]
    if wf:
        tp, fp, fn, h = rows[0]
        return 2 * tp / max(2 * tp + fp + fn, 1e-10) if h else float('nan')
    return thesis_fg(rows)


def report(path, out=print):
    D = json.load(open(path)); wf = 'wf' in path
    seqs = [s for s in D if not (wf and s == 'MovedObject')]
    out(f'\n{"=" * 110}\n{path}   ({len(seqs)} sequences)\n{"=" * 110}')
    F = {s: {k: F_seq(D[s]['rows'][k], wf) for k in SHOW} for s in seqs}
    mean = {k: float(np.nanmean([F[s][k] for s in seqs])) for k in SHOW}
    out('PER-FRAME F (mean over sequences)   gain vs MLP')
    for k in SHOW:
        out(f'  {k:16s} {mean[k]:.4f}   {mean[k] - mean["MLP"]:+.4f}')
    out('\nper sequence:  ' + '  '.join(f'{k:>9s}' for k in ['MLP', 'oracle', 'MLP+C5', 'MLP+ABG', 'MLP+C3', 'MLP+C2']))
    for s in seqs:
        out(f'  {s:18s}' + ''.join(f'{F[s][k]:11.4f}' for k in ['MLP', 'oracle', 'MLP+C5', 'MLP+ABG', 'MLP+C3', 'MLP+C2']))
    C = np.array([c for s in seqs for c in D[s]['comp']], np.float64).sum(0)
    v, abg, afg, dis, miss, fa, pos, mlp, mlptp = C
    out(f'\nPIXEL COMPOSITION (valid pixels, working resolution, pooled):  agreed-bg {abg / v:.3%}  agreed-fg {afg / v:.3%}  disputed {dis / v:.3%}')
    out(f'  GT-fg share of pixels {pos / v:.3%};  agreed MISSES = {miss / v:.3%} of pixels = {miss / max(pos, 1):.1%} of GT foreground')
    out(f'  agreed FALSE ALARMS = {fa / v:.3%} of pixels = {fa / max(mlp, 1):.1%} of the arbiter output')
    out(f'\nCANDIDATE SETS        size(%px)  share of ABG/AFG  GT-fg rate in set  coverage of agreed misses (C6/AFG: agreed FA)   AUC: cpb_score  guid_prob  -dist   n')
    tot_abg = sum(sum(c[1] for c in D[s]['comp']) for s in seqs)
    for k in SETS:
        n, npos, _ = np.array([D[s]['sets'][k] for s in seqs]).sum(0)
        A = np.array([x for s in seqs for x in D[s]['auc'][k]], np.float64)
        isfa = k in ('C6', 'AFG')
        cov = (n - npos) / max(fa, 1) if isfa else npos / max(miss, 1)
        rate = npos / max(n, 1)
        a = [auc(A[:, j] if not isfa else -A[:, j], A[:, 3] > 0 if not isfa else A[:, 3] == 0) for j in range(3)] if len(A) else [np.nan] * 3
        share = n / max(afg if isfa else abg, 1)
        out(f'  {k:5s} {"(FA)" if isfa else "    "}  {n / v:10.3%}  {share:15.1%}  {rate:17.3f}  {cov:30.1%}  {a[0]:13.3f} {a[1]:10.3f} {a[2]:7.3f}  {len(A)}')
    return mean, F


if __name__ == '__main__':
    for p in sys.argv[1:]:
        report(p)
