#!/usr/bin/env python3
"""
Future-work diagnostic (ANALYSIS ONLY, nothing is fitted or selected here).

Runs the frozen v1 pipeline (apply_arbiter.py, unchanged) on a target dataset and, on every scored frame, records
how much per-frame F could be gained if the arbiter were also allowed to decide a label-free CANDIDATE SUBSET of
the agreed pixels, and how separable that subset is with single cues.  The candidate sets are fixed a priori:

  agreed-background pixels (both branches say background; possible misses):
    C1  CPB change score in [0.25, 0.5)                 (CPB "almost" fired)
    C2  guidance foreground probability >= 0.2          (guidance "almost" fired)
    C3  within 3 px (working resolution) of any detection (CPB, guidance or arbiter output)
    C3w within 5 px
    C4  holes / gaps of the final arbiter mask (fill-holes + 5x5 closing)
    C5  C1 | C2 | C3 | C4
    ABG all agreed-background pixels (ceiling for misses)
  agreed-foreground pixels (both say foreground; possible false alarms):
    C6  guidance prob < 0.7 and CPB score < 0.75        (low-confidence agreement)
    AFG all agreed-foreground pixels

Scenario "MLP+S": v1 arbiter output, with the pixels of S given their ground-truth label (perfect decision on S).
"oracle": GT on disputed pixels (v1 ceiling).  Scored exactly like apply_arbiter.py (native GT, per-frame F).

Usage:  python -u diag_agreed.py limu|wallflower|lasiesta <apply_arbiter.py arguments ...>  --diag_out file.json
"""
import sys, os, json, time, inspect, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from scipy.ndimage import binary_fill_holes
import arbiter_mlp as AM
try:                                   # target-dataset modules: not needed for the CDnet diagnostic (diag_cdnet.py)
    import apply_arbiter as AA
    import limu_eval as LE
    import lasiesta_cpb_eval as LCE
    import wallflower_eval as W
    TARGETS = True
except ImportError:
    TARGETS = False

# ---- frame_features that also returns the max-over-channels CPB change score (code otherwise identical)
if 'arbiter_v2' in sys.modules:                 # v2 arbiter: start from its patched source (memory features)
    _src = sys.modules['arbiter_v2']._src
else:
    _src = inspect.getsource(AM.frame_features)
assert "info = dict(agree=ac," in _src
_src = _src.replace("info = dict(agree=ac,", "info = dict(scmax=np.stack(scs).max(0), agree=ac,")
exec(compile(_src, 'frame_features_diag', 'exec'), AM.__dict__)
_FF = AM.frame_features

SETS = ['C1', 'C2', 'C3', 'C3w', 'C4', 'C5', 'ABG', 'C6', 'AFG']
SCEN = ['MLP', 'oracle'] + [f'MLP+{s}' for s in SETS] + ['oracle+C5', 'oracle+ABG', 'oracle+ABG+AFG']
CUR = dict(ds=None, seq=None, arb=None, gt=None, valid=None)
DIAG = {}
rng = np.random.default_rng(0)
NS = 300          # pixels sampled per set per frame for the AUCs


def seq_entry():
    s = CUR['seq']
    if s not in DIAG:
        DIAG[s] = dict(rows={k: [] for k in SCEN}, comp=[], sets={k: [0, 0, 0] for k in SETS}, auc={k: [] for k in SETS})
    return DIAG[s]


def frame_diag(inf, rws, gfg, gp, gw):
    net, cols, mu, sd, thr = CUR['arb']
    s1 = inf['s1'] > 0; sc = inf['scmax']; g = gfg > 0
    vw = (gw != 85) & (gw != 170); pw = (gw == 255) & vw
    mlp = s1.copy(); orc = s1.copy()
    if rws is not None:
        p = net.predict((rws['X'].astype(np.float32)[:, cols] - mu) / sd)
        mlp[rws['ys'], rws['xs']] = p >= thr; orc[rws['ys'], rws['xs']] = rws['y'] > 0
    agree = s1 == g; abg = agree & ~s1; afg = agree & s1
    anyfg = s1 | g | mlp
    dil = lambda m, r: cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    filled = binary_fill_holes(mlp) | (cv2.morphologyEx(mlp.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0)
    S = {'C1': abg & (sc >= 0.25) & (sc < 0.5), 'C2': abg & (gp >= 0.2), 'C3': abg & dil(anyfg, 3), 'C3w': abg & dil(anyfg, 5),
         'C4': abg & filled & ~mlp, 'ABG': abg, 'C6': afg & (gp < 0.7) & (sc < 0.75), 'AFG': afg}
    S['C5'] = S['C1'] | S['C2'] | S['C3'] | S['C4']
    dist = cv2.distanceTransform((~anyfg).astype(np.uint8), cv2.DIST_L2, 3)
    E = seq_entry()
    E['comp'].append([int(vw.sum()), int((abg & vw).sum()), int((afg & vw).sum()), int((~agree & vw).sum()),
                      int((abg & pw).sum()), int((afg & vw & ~pw).sum()), int(pw.sum()),
                      int((mlp & vw).sum()), int((mlp & pw).sum())])
    for k in SETS:
        m = S[k] & vw
        E['sets'][k][0] += int(m.sum()); E['sets'][k][1] += int((m & pw).sum())
        E['sets'][k][2] += int((m & (abg if k not in ('C6', 'AFG') else afg) & vw).sum())
        ys, xs = np.nonzero(m)
        if len(ys):
            i = rng.choice(len(ys), min(NS, len(ys)), replace=False)
            E['auc'][k].append(np.stack([sc[ys[i], xs[i]], gp[ys[i], xs[i]], -dist[ys[i], xs[i]], pw[ys[i], xs[i]]], 1).astype(np.float32))
    # ---- scenario counts at native resolution, scored like apply_arbiter.py
    gt, valid = CUR['gt'], CUR['valid']
    if gt is None:                       # WallFlower: scored at working resolution (= GT resolution)
        gt, valid = pw, vw
    up = (lambda m: m) if m_shape_equal(gt, s1) else (lambda m: cv2.resize(m.astype(np.uint8), (gt.shape[1], gt.shape[0]),
                                                                            interpolation=cv2.INTER_NEAREST) > 0)
    mlp_n, orc_n = up(mlp), up(orc)
    hasfg = bool((gt & valid).any())
    def cnt(m):
        return (int((m & gt & valid).sum()), int((m & ~gt & valid).sum()), int((~m & gt & valid).sum()), hasfg)
    def fix(base, keys):
        m = base.copy()
        for k in keys:
            Sn = up(S[k]); m[Sn] = gt[Sn]
        return m
    E['rows']['MLP'].append(cnt(mlp_n)); E['rows']['oracle'].append(cnt(orc_n))
    for k in SETS:
        E['rows'][f'MLP+{k}'].append(cnt(fix(mlp_n, [k])))
    E['rows']['oracle+C5'].append(cnt(fix(orc_n, ['C5'])))
    E['rows']['oracle+ABG'].append(cnt(fix(orc_n, ['ABG'])))
    E['rows']['oracle+ABG+AFG'].append(cnt(fix(orc_n, ['ABG', 'AFG'])))
    CUR['gt'] = None


def m_shape_equal(a, b):
    return a.shape == b.shape


def ff(M, rgb, rgbp, gfg, gp, gpp, gw, L):
    inf, rws = _FF(M, rgb, rgbp, gfg, gp, gpp, gw, L)
    try:
        frame_diag(inf, rws, gfg, gp, gw)
    except Exception:
        traceback.print_exc(); raise
    return inf, rws
AM.frame_features = ff

# ---- hooks that tell the diagnostic which sequence / native GT is current
if TARGETS:
    _seq_gt = LE.Seq.gt
    def _gt(self, n):
        g = _seq_gt(self, n); CUR['gt'] = np.asarray(g, bool); CUR['valid'] = np.ones_like(CUR['gt']); return g
    LE.Seq.gt = _gt
    _run_limu = AA.run_limu_seq
    def _rls(seq, a, arb, args):
        CUR['seq'] = seq; dump(); return _run_limu(seq, a, arb, args)
    AA.run_limu_seq = _rls
    _sw = W.script_windows
    def _sw2(d):
        CUR['seq'] = os.path.basename(os.path.normpath(d)); CUR['gt'] = None; return _sw(d)
    W.script_windows = _sw2
    _rg = LCE.read_gt
    def _rg2(path):
        fg, v = _rg(path); CUR['gt'], CUR['valid'] = fg, v; return fg, v
    LCE.read_gt = _rg2
    _tol = LCE.train_or_load
    def _tol2(sid, *a, **k):
        CUR['seq'] = sid; DIAG.pop(sid, None); dump(); return _tol(sid, *a, **k)
    LCE.train_or_load = _tol2
_load = AM.load_mlp
def _load2(*a, **k):
    r = _load(*a, **k); CUR['arb'] = r[:5]; return r
AM.load_mlp = _load2


def dump():
    if not CUR.get('out'):
        return
    out = {}
    for s, E in DIAG.items():
        out[s] = dict(rows=E['rows'], comp=E['comp'], sets=E['sets'],
                      auc={k: (np.round(np.concatenate(v), 4).tolist() if v else []) for k, v in E['auc'].items()})
    tmp = CUR['out'] + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(out, fh)
    os.replace(tmp, CUR['out'])


if __name__ == '__main__':
    if not TARGETS:
        raise SystemExit('target-dataset modules (apply_arbiter, limu_eval, ...) not found: use diag_cdnet.py for CDnet')
    i = sys.argv.index('--diag_out'); CUR['out'] = sys.argv[i + 1]; del sys.argv[i:i + 2]
    CUR['ds'] = sys.argv[1]
    if os.path.exists(CUR['out']) and CUR['ds'] == 'lasiesta':       # resume: keep finished sequences
        for s, e in json.load(open(CUR['out'])).items():
            DIAG[s] = dict(rows={k: [tuple(r) for r in v] for k, v in e['rows'].items()}, comp=e['comp'], sets=e['sets'],
                           auc={k: ([np.array(v, np.float32)] if v else []) for k, v in e['auc'].items()})
    t0 = time.time()
    AA.main()
    dump()
    print(f'diagnostic written to {CUR["out"]} ({(time.time() - t0) / 60:.1f} min)', flush=True)
