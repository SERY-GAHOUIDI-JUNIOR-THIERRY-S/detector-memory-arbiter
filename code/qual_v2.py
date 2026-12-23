#!/usr/bin/env python3
"""Masks of a v2 arbiter on chosen frames (same frozen pipeline as apply_arbiter_v2.py), for the qualitative figure.
python qual_v2.py --frames wallflower:TimeOfDay:1850,lasiesta:O_SU_02:298 --save out.npz <apply_arbiter_v2 arguments>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import apply_arbiter_v2 as AV2
import arbiter_v2 as V2
import arbiter_mlp as AM
import apply_arbiter as AA
import wallflower_eval as W
import lasiesta_cpb_eval as LCE

WANT, OUT, CUR = {}, {}, {'seq': None, 'n': None, 'arb': None}
_load = AM.load_mlp
def _load2(*a, **k):
    r = _load(*a, **k); CUR['arb'] = r[:5]; return r
AM.load_mlp = _load2
_sw = W.script_windows
def _sw2(d):
    tr, run, ev = _sw(d); CUR['seq'] = os.path.basename(os.path.normpath(d)); CUR['n'] = int(ev); return tr, run, ev
W.script_windows = _sw2
_tol = LCE.train_or_load
def _tol2(sid, *a, **k):
    CUR['seq'] = sid; return _tol(sid, *a, **k)
LCE.train_or_load = _tol2
_rg = LCE.read_gt
def _rg2(path):
    CUR['n'] = LCE.num(path) if path else None; return _rg(path)
LCE.read_gt = _rg2
_ff = AM.frame_features
def ff(M, rgb, rgbp, gfg, gp, gpp, gw, L):
    inf, rws = _ff(M, rgb, rgbp, gfg, gp, gpp, gw, L)
    key = (CUR['seq'], CUR['n'])
    if key in WANT:
        net, cols, mu, sd, thr = CUR['arb']; mlp = inf['s1'] > 0
        if rws is not None:
            p = net.predict((rws['X'].astype(np.float32)[:, cols] - mu) / sd); mlp[rws['ys'], rws['xs']] = p >= thr
        OUT[f'{WANT[key]}__{key[0]}__{key[1]}'] = mlp.copy()
    return inf, rws
AM.frame_features = ff

if __name__ == '__main__':
    i = sys.argv.index('--frames'); spec = sys.argv[i + 1]; del sys.argv[i:i + 2]
    j = sys.argv.index('--save'); save = sys.argv[j + 1]; del sys.argv[j:j + 2]
    for t in spec.split(','):
        ds, s, n = t.split(':'); WANT[(s, int(n))] = ds
    k = sys.argv.index('--memory'); AV2.MEMDIR = sys.argv[k + 1]; del sys.argv[k:k + 2]
    AA.main()
    np.savez_compressed(save, **OUT); print('saved', list(OUT))
