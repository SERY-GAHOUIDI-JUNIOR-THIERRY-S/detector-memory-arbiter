#!/usr/bin/env python3
"""
CDnet GO / NO-GO diagnostic for extending the arbiter to agreed pixels (protocol-clean: source domain only).

Same candidate sets and scenarios as diag_agreed.py, computed on the 10 CDnet VALIDATION videos of the v1 split
(seed 2026), 150 evenly spaced ROI frames each, scored at working resolution.  Nothing is trained.

Decision rule fixed in advance:  GO for a candidate set S if  F(MLP+S) - F(MLP) >= 0.03  on CDnet validation
(mean per-frame F over the 10 videos) AND the GT-foreground rate inside S is >= 0.05 (otherwise a learned decision
on S has too few positives to be reliable).  The smallest set that passes is the one carried forward.

Example (laptop; same folders as the v1 runs):
  python -u diag_cdnet.py --root "D:/CDnet2014/dataset" --cache "D:/caches/cdnet_deeplab" --cpb_out cdnet_runs ^
      --model ../models/deeplabv3plus/mlp_ALL+noA_final.npz --json ../models/deeplabv3plus/mlp_ALL+noA_final.json ^
      --diag_out diag_cdnet_val_deeplab.json
  python diag_summary.py diag_cdnet_val_deeplab.json
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag_agreed as DG            # installs the hooks (frame_features with score map, sequence tracking)
import arbiter_mlp as AM

VAL = ['badWeather__skating', 'baseline__office', 'cameraJitter__sidewalk', 'dynamicBackground__boats',
       'intermittentObjectMotion__winterDriveway', 'lowFramerate__tramCrossroad_1fps', 'nightVideos__winterStreet',
       'shadow__cubicle', 'thermal__park', 'turbulence__turbulence3']

_ev = AM.extract_video
def _ev2(vd, cat, vid, tag, *a, **k):
    DG.CUR['seq'] = tag; DG.CUR['gt'] = None; DG.DIAG.pop(tag, None)
    r = _ev(vd, cat, vid, tag, *a, **k); DG.dump(); return r
AM.extract_video = _ev2

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True); ap.add_argument('--cache', required=True)
    ap.add_argument('--cpb_out', default='cdnet_runs'); ap.add_argument('--model', required=True); ap.add_argument('--json', default=None)
    ap.add_argument('--work', default='diag_cdnet_work', help='scratch folder (features are re-extracted here, v1 files untouched)')
    ap.add_argument('--n_frames', type=int, default=150); ap.add_argument('--budget', type=float, default=160 * 120)
    ap.add_argument('--videos', default='val', help="'val' (default, the go/no-go set) or 'all'")
    ap.add_argument('--diag_out', required=True)
    a = ap.parse_args()
    DG.CUR['out'] = a.diag_out; DG.CUR['ds'] = 'cdnet'
    DG.NS = 60                                         # fewer AUC samples per frame: keeps the json small (~25 MB)
    AM.load_mlp(a.model, a.json)                       # sets DG.CUR['arb']
    a.only = ','.join(v.replace('__', '/') for v in VAL) if a.videos == 'val' else ''
    AM.cmd_extract(a)
    DG.dump()
    print('diagnostic written to', a.diag_out)
