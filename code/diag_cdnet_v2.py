#!/usr/bin/env python3
"""
The single pre-agreed RE-RUN of the CDnet agreed-pixel go/no-go diagnostic, with the v2 arbiter (Detic + memory).
Same candidate subsets, same scoring, same rule as diag_cdnet.py (GO if gain >= 0.03 AND foreground share >= 5%),
on the 10 CDnet validation videos.  Features are re-extracted into --work (v1/v2 folders untouched).

python -u diag_cdnet_v2.py --root <CDnet2014> --cache ..\\caches_v2\\cdnet_detic --memory ..\\caches_v2\\cdnet_detic_memory
    --cpb_out ..\\cdnet_runs --sparse 1 --frames_cache ..\\drl_cache_deeplab --split_from ..\\arbiter_runs\\split.json
    --model ..\\arbiter_runs_v2_detic\\models\\mlp_detic_mem_final.npz --work ..\\diag_cdnet_work_v2 --diag_out ..\\diag_cdnet_val_v2.json
python diag_summary.py ..\\diag_cdnet_val_v2.json > ..\\diag_cdnet_val_v2.txt
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arbiter_v2 as V2               # first: memory features
import diag_agreed as DG              # then: score map + candidate-set diagnostic on top of the v2 features
import arbiter_mlp as AM
from diag_cdnet import VAL

_ev = V2.extract_video_v2
def _ev2(vd, cat, vid, tag, *a, **k):
    DG.CUR['seq'] = tag; DG.CUR['gt'] = None; DG.DIAG.pop(tag, None)
    r = _ev(vd, cat, vid, tag, *a, **k); DG.dump(); return r
V2.extract_video_v2 = _ev2

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True); ap.add_argument('--cache', required=True); ap.add_argument('--memory', required=True)
    ap.add_argument('--cpb_out', default='cdnet_runs'); ap.add_argument('--model', required=True); ap.add_argument('--json', default=None)
    ap.add_argument('--work', default='diag_cdnet_work_v2'); ap.add_argument('--split_from', default='')
    ap.add_argument('--sparse', type=int, default=0); ap.add_argument('--frames_cache', default='')
    ap.add_argument('--n_frames', type=int, default=150); ap.add_argument('--budget', type=float, default=160 * 120)
    ap.add_argument('--diag_out', required=True)
    a = ap.parse_args()
    DG.CUR['out'] = a.diag_out; DG.CUR['ds'] = 'cdnet'; DG.NS = 60
    AM.load_mlp(a.model, a.json)
    a.only = ','.join(v.replace('__', '/') for v in VAL)
    V2.cmd_extract(a)
    DG.dump()
    print('diagnostic written to', a.diag_out)
