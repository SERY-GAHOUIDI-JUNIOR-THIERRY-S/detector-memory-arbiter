#!/usr/bin/env python3
"""
Frozen target evaluation of the v2 arbiters (apply_arbiter.py, unchanged, + the v2 memory features).
The semantic memory of each target sequence is computed from the guidance on that sequence's CPB training window,
exactly as on CDnet (K = 50 evenly spaced frames, mean probability and foreground frequency at cache resolution,
resized bilinearly to the working size). Nothing is fitted or tuned here.
  LIMU       : training window = frames 0-399
  WallFlower : official script.txt Train window
  LASIESTA   : rule A training window, frames 1..N
Usage: python -u apply_arbiter_v2.py limu|wallflower|lasiesta <apply_arbiter.py arguments> --memory <folder of <seq>.npz>
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import arbiter_v2 as V2                      # extends arbiter_mlp (features + memory hook) before anything else
import apply_arbiter as AA
import wallflower_eval as W
import lasiesta_cpb_eval as LCE

MEMDIR = None


def _set(seq, allowed):
    p = os.path.join(MEMDIR, f'{seq}.npz')
    mp, mf, used = V2.memory_from_cache(p, allowed)
    V2.set_memory((mp, mf), seq)
    V2.P(f'  memory {seq}: {len(used)} frames ({used[0]}..{used[-1]}) from {p}')


_rls = AA.run_limu_seq
def _rls2(seq, a, arb, args):
    _set(seq, set(range(a.ntrain)))
    return _rls(seq, a, arb, args)
AA.run_limu_seq = _rls2

_sw = W.script_windows
def _sw2(d):
    tr, run, ev = _sw(d)
    _set(os.path.basename(os.path.normpath(d)), set(int(n) for n in tr))
    return tr, run, ev
W.script_windows = _sw2

_tol = LCE.train_or_load
def _tol2(sid, rule, ca, frames, tr, ww, wh, *x, **k):
    _set(sid, set(LCE.num(frames[i]) for i in tr))
    return _tol(sid, rule, ca, frames, tr, ww, wh, *x, **k)
LCE.train_or_load = _tol2

if __name__ == '__main__':
    i = sys.argv.index('--memory'); MEMDIR = sys.argv[i + 1]; del sys.argv[i:i + 2]
    AA.main()
