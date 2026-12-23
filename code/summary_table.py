#!/usr/bin/env python3
"""Rebuild the per-dataset results of the four variants (Table I of the letter) from the per-frame counts in
results/target_runs, without any dataset.  python summary_table.py"""
import os, sys, csv, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import limu_metrics as LM

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'target_runs')
VARIANTS = [('deeplab_mem', 'DeepLabV3+ + memory'), ('pspnet_mem', 'PSPNet + memory'), ('detic', 'Detic'), ('detic_mem', 'Detic + memory (main)')]


def limu(v, key='MLP'):
    out = []
    for s in ('CameraParameter', 'Intersection', 'LightSwitch'):
        with open(os.path.join(RUNS, f'limu_{v}', f'limu_{s}_perframe.csv'), newline='') as fh:
            rows = [(int(r[f'{key}_tp']), int(r[f'{key}_fp']), int(r[f'{key}_fn']), r[f'{key}_has_fg'] == 'True') for r in csv.DictReader(fh)]
        out.append(LM.metrics(rows)['thesis_fg'])
    return float(np.mean(out))


def wallflower(v, key='MLP'):
    R = json.load(open(os.path.join(RUNS, f'wf_{v}', 'wallflower_results.json')))['results']
    return float(np.mean([R[s][key]['score'] for s in R if s != 'MovedObject']))


def lasiesta(v, key='MLP'):
    vals = []
    for f in sorted(glob.glob(os.path.join(RUNS, f'las_{v}', 'seq', '*.json'))):
        rows = [(r[1], r[2], r[3], r[5]) for r in json.load(open(f))['rows'][key]]
        vals.append(LM.metrics(rows)['thesis_fg'])
    return float(np.mean(vals))


if __name__ == '__main__':
    print(f'{"Arbiter variant":26s} {"LIMU":>7s} {"WF":>7s} {"LAS":>7s} {"Mean":>7s}')
    for v, name in VARIANTS:
        r = [limu(v), wallflower(v), lasiesta(v)]
        print(f'{name:26s} ' + ' '.join(f'{x:7.3f}' for x in r) + f' {np.mean(r):7.3f}')
    r = [limu('detic', 'guidance'), wallflower('detic', 'guidance'), lasiesta('detic', 'guidance')]
    print(f'{"Detic alone (12 classes)":26s} ' + ' '.join(f'{x:7.3f}' for x in r) + f' {np.mean(r):7.3f}')
    r = [limu('detic_mem', 'oracle'), wallflower('detic_mem', 'oracle'), lasiesta('detic_mem', 'oracle')]
    print(f'{"Oracle (Detic guidance)":26s} ' + ' '.join(f'{x:7.3f}' for x in r) + f' {np.mean(r):7.3f}')
