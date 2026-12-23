#!/usr/bin/env python3
"""
v2 results vs v1 and the baselines, with the v1 statistics (stats_tests.py, unchanged):
LASIESTA: exact Wilcoxon over the 20 sequences + Holm + hierarchical bootstrap; LIMU: block bootstrap;
WallFlower: per-sequence wins/losses only.  Usage: python stats_v2.py --runs ../runs_v2 [--variants detic_mem,detic]
"""
import os, sys, csv, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import stats_tests as ST
import limu_metrics as LM

NAMES = {'detic_mem': 'v2 Detic + memory', 'detic': 'v2 Detic', 'deeplab_mem': 'v2 DeepLabV3+ + memory',
         'pspnet_mem': 'v2 PSPNet + memory'}


def add_systems(runs, variants):
    las0, limu0 = ST.las_systems, ST.limu_systems
    def las():
        S = las0()
        for v in variants:
            d = os.path.join(runs, f'las_{v}', 'seq')
            if os.path.isdir(d):
                S[NAMES[v]] = (lambda s, d=d: [(r[1], r[2], r[3], r[5]) for r in json.load(open(f'{d}/{s}.json'))['rows']['MLP']])
                if v.startswith('detic'):
                    S['Detic alone'] = (lambda s, d=d: [(r[1], r[2], r[3], r[5]) for r in json.load(open(f'{d}/{s}.json'))['rows']['guidance']])
        return S
    def limu():
        S = limu0()
        for v in variants:
            d = os.path.join(runs, f'limu_{v}')
            if os.path.exists(os.path.join(d, 'limu_LightSwitch_perframe.csv')):
                def g(s, d=d, key='MLP'):
                    with open(f'{d}/limu_{s}_perframe.csv', newline='') as fh:
                        return [(int(r[f'{key}_tp']), int(r[f'{key}_fp']), int(r[f'{key}_fn']), r[f'{key}_has_fg'] == 'True') for r in csv.DictReader(fh)]
                S[NAMES[v]] = g
                if v.startswith('detic'):
                    S['Detic alone'] = (lambda s, d=d: g(s, d, 'guidance'))
        return S
    ST.las_systems, ST.limu_systems = las, limu


def table(runs, variants):
    """Mean per-frame F per dataset: v1 values recomputed from the v1 result files, v2 from runs."""
    out = {}
    for ds in ('limu', 'lasiesta'):
        S = (ST.limu_systems if ds == 'limu' else ST.las_systems)()
        seqs = (['CameraParameter', 'Intersection', 'LightSwitch'] if ds == 'limu' else
                sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{ST.H}/lasiesta_arbiters/deeplab/seq/*.json')))
        out[ds] = {}
        for n, f in S.items():
            try:
                out[ds][n] = {s: LM.metrics(f(s))['thesis_fg'] for s in seqs}
            except Exception:
                pass
    wf = {}
    for v in variants:
        p = os.path.join(runs, f'wf_{v}', 'wallflower_results.json')
        if os.path.exists(p):
            R = json.load(open(p))['results']
            wf[NAMES[v]] = {s: R[s]['MLP']['score'] for s in R if s != 'MovedObject'}
            if v.startswith('detic'):
                wf['Detic alone'] = {s: R[s]['guidance']['score'] for s in R if s != 'MovedObject'}
    out['wallflower'] = wf
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', default='../results/target_runs'); ap.add_argument('--variants', default='detic_mem,detic')
    ap.add_argument('--B', type=int, default=2000); ap.add_argument('--out', default='../results/stats')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); V = a.variants.split(',')
    add_systems(a.runs, V)
    T = table(a.runs, V)
    json.dump(T, open(os.path.join(a.out, 'per_sequence_F.json'), 'w'), indent=1)
    show = ['Arbiter (DeepLab)', 'Arbiter (PSPNet)', 'ZBS', 'Detic alone'] + [NAMES[v] for v in V]
    print('\nMEAN PER-FRAME F (LIMU 3 seq., LASIESTA 20 seq.)')
    for ds in ('limu', 'lasiesta'):
        print(f'  {ds}: ' + '  '.join(f'{n} {np.mean(list(T[ds][n].values())):.4f}' for n in show if n in T[ds]))
    if T['wallflower']:
        print('  wallflower (6 seq.): ' + '  '.join(f'{n} {np.mean(list(v.values())):.4f}' for n, v in T['wallflower'].items()))
    comps = ['Arbiter (DeepLab)', 'Arbiter (PSPNet)', 'ZBS', 'Detic alone', 'CPB'] + [NAMES[v] for v in V]
    for ds in ('lasiesta', 'limu'):
        for v in V:
            ref = NAMES[v]
            if ref not in T[ds]:
                continue
            res = ST.analyse(ds, ref, [c for c in comps if c != ref], a.B, 10)
            ST.show(ds, ref, res)
            json.dump(dict(dataset=ds, ref=ref, B=a.B, results=res), open(os.path.join(a.out, f'{ds}__{v}.json'), 'w'), indent=1)
