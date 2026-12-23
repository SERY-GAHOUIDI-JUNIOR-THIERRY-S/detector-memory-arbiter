#!/usr/bin/env python3
"""
================================================================================
ARBITER v2 (future work): semantic-memory features + optional Detic guidance.  Same recipe as v1 otherwise.
================================================================================
What changes with respect to arbiter_mlp.py (v1, untouched; imported and extended here)
  * 3 SEMANTIC-MEMORY features (group 'M'), computed from the guidance on the background-initialisation window
    (= the frames the CPB model is trained on; no ground truth):
        mem_prob   mean guidance foreground probability over the memory frames, at pixel p
        mem_freq   fraction of the memory frames in which the guidance said foreground at p
        mem_dprob  guid_prob(p, t) - mem_prob(p)      (what the guidance sees now that it did not see before)
    Memory maps are computed at the cache resolution (mean over K = 50 evenly spaced frames) and resized
    bilinearly to the CPB working size, identically on CDnet and on the targets.
  * Guidance can be a v1 dense cache (ADE20K DeepLabV3+ / PSPNet, every 2nd ROI frame) or a SPARSE cache
    (Detic, made by detic_to_guidance.py: only the 150 arbiter frames + the guided frame before each).
    In both cases the frames are selected exactly as in v1: guided frames = every 2nd temporal-ROI frame,
    150 evenly spaced among those with a GT file. For a sparse cache the frame list is rebuilt from the dataset
    and checked against a v1 cache (--frames_cache).
  * Split = the v1 split.json (copied with --split_from), so training / validation videos are identical.

Sub-commands (run from the folder that holds arbiter_mlp.py; Windows PowerShell, one line each)
  extract  python -u arbiter_v2.py extract --root <CDnet2014> --cache <guidance cache> --memory <memory cache>
               --cpb_out <cdnet_runs> --work <new work folder> --split_from <v1 work>\\split.json
               [--sparse 1 --frames_cache <v1 drl_cache_deeplab>]           (Detic)
  train    python -u arbiter_v2.py train --work <work folder> --features ALL,-A --name <name>
               (ALL,-A = v1 features + M;  ALL,-A,-M = v1 features only)
Nothing here touches the v1 folders: every output goes to --work.
"""
import sys, os, json, time, glob, re, shutil, inspect, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import arbiter_mlp as AM

E, P, Bar = AM.E, AM.P, AM.Bar
MEM = ['mem_prob', 'mem_freq', 'mem_dprob']
MEM_K = 50
if 'mem_prob' not in AM.FEATURES:
    AM.FEATURES = AM.FEATURES + MEM
    AM.GROUPS['M'] = list(MEM); AM.GROUP_NAMES['M'] = 'semantic memory'; AM.ALL_GROUPS.append('M')
AM.VERSION = 'arb2'
FEATURES = AM.FEATURES

# ---------------------------------------------------------------- memory maps + frame_features hook
MEM_STATE = {'raw': None, 'by_shape': {}, 'name': None}


def evenly(lst, k):
    lst = list(lst)
    if not lst:
        return []
    return sorted(set(lst[i] for i in np.linspace(0, len(lst) - 1, min(k, len(lst))).round().astype(int)))


def memory_from_cache(path, allowed=None, k=MEM_K):
    """Mean probability and foreground frequency over k evenly spaced cached frames (restricted to `allowed`)."""
    z = np.load(path)
    nums = [int(n) for n in z['nums']]
    idx = [i for i, n in enumerate(nums) if allowed is None or n in allowed]
    if not idx:
        raise RuntimeError(f'{path}: no memory frame inside the training window')
    idx = evenly(idx, k)
    pr = z['prob']; gu = z['guid']
    scale = 255.0 if pr.dtype == np.uint8 else 1.0
    mp = np.zeros(pr.shape[1:], np.float64); mf = np.zeros(pr.shape[1:], np.float64)
    for i in idx:
        mp += pr[i].astype(np.float32) / scale; mf += (gu[i] > 127)
    return (mp / len(idx)).astype(np.float32), (mf / len(idx)).astype(np.float32), [nums[i] for i in idx]


def set_memory(maps, name=''):
    MEM_STATE['raw'] = None if maps is None else (maps[0], maps[1]); MEM_STATE['by_shape'] = {}; MEM_STATE['name'] = name


def _maps(shape):
    if MEM_STATE['raw'] is None:
        raise RuntimeError('semantic memory not set for this video (set_memory)')
    if shape not in MEM_STATE['by_shape']:
        H, W = shape
        MEM_STATE['by_shape'][shape] = tuple(cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) for m in MEM_STATE['raw'])
    return MEM_STATE['by_shape'][shape]


def MEM_HOOK(ys, xs, gp):
    mp, mf = _maps(gp.shape)
    return {'mem_prob': mp[ys, xs], 'mem_freq': mf[ys, xs], 'mem_dprob': gp[ys, xs] - mp[ys, xs]}


AM.MEM_HOOK = MEM_HOOK
_src = inspect.getsource(AM.frame_features)
_key = "X = np.stack([np.asarray(cols[f], np.float32) for f in FEATURES], 1)"
if 'MEM_HOOK' not in _src:
    assert _key in _src, 'arbiter_mlp.frame_features has an unexpected form'
    _src = _src.replace(_key, "cols.update(MEM_HOOK(ys, xs, gp)); " + _key)
    exec(compile(_src, 'frame_features_v2', 'exec'), AM.__dict__)


# ---------------------------------------------------------------- guidance sources
def list_nums(d):
    out = []
    for fn in os.listdir(d):
        if fn.lower().endswith(('.jpg', '.png')):
            m = re.findall(r'\d+', fn)
            if m:
                out.append(int(m[-1]))
    return sorted(out)


class Sparse:
    """Detic (or any) cache holding only some frames: random access by frame number."""
    def __init__(self, path):
        z = np.load(path)
        self.nums = [int(n) for n in z['nums']]; self.ix = {n: i for i, n in enumerate(self.nums)}
        self.G, self.Pr = z['guid'], z['prob']

    def get(self, n):
        i = self.ix.get(n)
        return (None, None) if i is None else (self.G[i], self.Pr[i].astype(np.float32))


def extract_video_v2(vd, cat, vid, tag, gp_path, a, k, nv):
    out_path = os.path.join(a.work, 'feats', tag + '.npz')
    if os.path.exists(out_path):
        try:
            z = np.load(out_path, allow_pickle=False)
            if str(z['version']) == AM.VERSION and int(z['n_frames_req']) == a.n_frames and [str(f) for f in z['features']] == FEATURES:
                P(f'[{k}/{nv}] {tag}: done -> skip'); return 'done'
        except Exception:
            pass
    if not os.path.exists(gp_path):
        P(f'[{k}/{nv}] {tag}: NO guidance cache {gp_path} -> skip'); return 'nocache'
    mem_path = os.path.join(a.memory, tag + '.npz')
    if not os.path.exists(mem_path):
        P(f'[{k}/{nv}] {tag}: NO memory cache {mem_path} -> skip'); return 'nomemory'
    mp = os.path.join(a.cpb_out, 'trained_models', tag + '.npz')
    if not (os.path.exists(mp) and os.path.exists(mp[:-4] + '.json')):
        P(f'[{k}/{nv}] {tag}: NO trained CPB model -> skip'); return 'nomodel'
    t0 = time.time()
    r0, r1 = [int(x) for x in open(os.path.join(vd, 'temporalROI.txt')).read().split()[:2]]
    inp, gtd = os.path.join(vd, 'input'), os.path.join(vd, 'groundtruth')
    ipath = lambda n: os.path.join(inp, f'in{n:06d}.jpg')
    # ---- frame list (v1 rule) ----
    if a.sparse:
        cnums = [n for n in list_nums(inp) if r0 <= n <= r1][::2]
        if a.frames_cache:
            fc = os.path.join(a.frames_cache, tag + '.npz')
            ref = [int(x) for x in np.load(fc)['nums']]
            if ref != cnums:
                raise RuntimeError(f'{tag}: rebuilt frame list differs from the v1 cache {fc} ({len(cnums)} vs {len(ref)} frames)')
        src = Sparse(gp_path)
    else:
        z = np.load(gp_path)
        if 'prob' not in z.files:
            raise RuntimeError(f"{gp_path} has no 'prob' array")
        cnums = [int(x) for x in z['nums']]; z.close()
    H, W = cv2.imread(ipath(cnums[0])).shape[:2]; ww, wh = E.work_size(W, H, a.budget)
    models, meta = E.load_models(mp)
    if meta.get('work') != [ww, wh]:
        raise RuntimeError(f'{tag}: saved CPB model is {meta.get("work")} but --budget gives {[ww, wh]}')
    # ---- semantic memory: training window of the CPB model = frames before the ROI ----
    pre = set(n for n in list_nums(inp) if n < r0)
    mprob, mfreq, mused = memory_from_cache(mem_path, pre)
    set_memory((mprob, mfreq), tag)
    rd = lambda n: cv2.cvtColor(cv2.resize(cv2.imread(ipath(n)), (ww, wh), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2RGB).astype(np.float32)
    L = E.locked_args(0.0); L.sigema = 0.8
    cand = [i for i, n in enumerate(cnums) if r0 <= n <= r1 and os.path.exists(os.path.join(gtd, f'gt{n:06d}.png'))]
    if not cand:
        P(f'[{k}/{nv}] {tag}: no guided ROI frame with GT -> skip'); return 'noframes'
    sel = sorted(set(cand[j] for j in np.linspace(0, len(cand) - 1, min(a.n_frames, len(cand))).round().astype(int)))
    P(f'[{k}/{nv}] {tag}  {W}x{H} -> {ww}x{wh}  ROI {r0}-{r1}  guided ROI frames {len(cand)}  sampled {len(sel)}  '
      f'CPB models {len(models)}  memory frames {len(mused)}  guidance {"sparse" if a.sparse else "dense"}')
    active = {}
    if len(models) > 1:
        last = cnums[sel[-1]]; seq = [n for n in range(r0, last + 1) if os.path.exists(ipath(n))]
        want = set(cnums[i] for i in sel); act = 0; sw = 0
        bar = Bar(len(seq), 'switch state')
        for n in seq:
            rgb = rd(n); m = models[act].detect(rgb, (wh, ww), L)
            if np.mean(m > 127) > L.trigger:
                fr = [float(np.mean(mm.detect(rgb, (wh, ww), L) > 127)) for mm in models]; b = int(np.argmin(fr))
                if b != act:
                    act, sw = b, sw + 1
            if n in want:
                active[n] = act
            bar.update()
        bar.close(); P(f'  model switches over the ROI: {sw}')
    if not a.sparse:
        SG, SP = AM.NpyStream(gp_path, 'guid'), AM.NpyStream(gp_path, 'prob')
    acc = {k_: [] for k_ in ('X', 'y', 'cpb', 'guid', 'fwp', 'fwb', 'fidx')}
    frames, agree, gtfg, valid = [], [], [], []
    check = 0; nfr = 0
    bar = Bar(len(sel), 'features')
    for i in sel:
        n = cnums[i]
        if a.sparse:
            gcur, pcur = src.get(n)
            if gcur is None:
                raise RuntimeError(f'{tag}: frame {n} missing from the sparse guidance cache {gp_path}')
            pprev = src.get(cnums[i - 1])[1] if i > 0 else None
            if i > 0 and pprev is None:
                raise RuntimeError(f'{tag}: previous guided frame {cnums[i - 1]} missing from {gp_path}')
        else:
            gcur, gprev = SG.get(i); pcur, pprev = SP.get(i)
        gt = cv2.imread(os.path.join(gtd, f'gt{n:06d}.png'), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            bar.update(); continue
        gw = cv2.resize(gt, (ww, wh), interpolation=cv2.INTER_NEAREST)
        if not ((gw != 85) & (gw != 170)).any():
            bar.update(); continue
        rgb = rd(n); rgbp = rd(n - 1) if os.path.exists(ipath(n - 1)) else rgb
        gfg = cv2.resize((gcur > 127).astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST)
        gp = cv2.resize(pcur.astype(np.float32), (ww, wh), interpolation=cv2.INTER_LINEAR)
        gpp = cv2.resize(pprev.astype(np.float32), (ww, wh), interpolation=cv2.INTER_LINEAR) if pprev is not None else gp
        M = models[active.get(n, 0)]
        info, rows = AM.frame_features(M, rgb, rgbp, gfg, gp, gpp, gw, L)
        fi = len(frames)
        frames.append(n); agree.append(info['agree']); gtfg.append(info['gt_fg']); valid.append(info['valid'])
        check += info['check']; nfr += 1
        if rows is not None:
            for k_ in ('X', 'y', 'cpb', 'guid', 'fwp', 'fwb'):
                acc[k_].append(rows[k_])
            acc['fidx'].append(np.full(len(rows['y']), fi, np.int32))
        bar.update()
    bar.close()
    if not a.sparse:
        SG.close(); SP.close()
    if not frames:
        P(f'  {tag}: no scorable frame -> skip'); return 'noframes'
    cat_ = lambda k_, dt, w=None: (np.concatenate(acc[k_]) if acc[k_] else np.zeros((0, w) if w else 0, dt))
    D = dict(X=cat_('X', np.float16, len(FEATURES)), y=cat_('y', np.uint8), cpb=cat_('cpb', np.uint8),
             guid=cat_('guid', np.uint8), fwp=cat_('fwp', np.uint8), fwb=cat_('fwb', np.uint8),
             fidx=cat_('fidx', np.int32), frames=np.array(frames, np.int32), agree=np.stack(agree).astype(np.int64),
             gt_fg=np.array(gtfg, np.int64), valid=np.array(valid, np.int64), features=np.array(FEATURES),
             cat=np.array(cat), video=np.array(vid), version=np.array(AM.VERSION), n_frames_req=np.array(a.n_frames),
             work=np.array([ww, wh]), n_models=np.array(len(models)), memory_frames=np.array(mused, np.int32),
             guidance=np.array(os.path.abspath(gp_path)))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    AM.save_npz(out_path, **D)
    v = AM.load_video(out_path)
    m = {s: AM.video_metrics(v, dec) for s, dec in AM.base_decisions(v).items()}
    nd = len(v['y'])
    P(f'  disputed px {nd} ({nd / max(nfr, 1):.0f}/frame, {100 * v["y"].mean() if nd else 0:.0f}% GT-fg)  '
      f'agreement check {"OK" if check == 0 else f"MISMATCH {check} px"}  {(time.time() - t0) / 60:.1f} min')
    P('  F (official, working size): ' + '  '.join(f'{s} {AM.CM.fmt(m[s]["F"], 5)}' for s in m))
    return 'ok'


def cmd_extract(a):
    os.makedirs(a.work, exist_ok=True); AM.tee(os.path.join(a.work, 'extract_log.txt'))
    if a.split_from:
        dst = os.path.join(a.work, 'split.json')
        if not os.path.exists(dst):
            shutil.copyfile(a.split_from, dst)
    vids = AM.video_list(a.root, a.cache)
    if a.only:
        keep = [x.replace('\\', '/') for x in a.only.split(',')]
        vids = [v for v in vids if v[1] in keep or f'{v[1]}/{v[2]}' in keep]
    P(f'\n### {time.strftime("%Y-%m-%d %H:%M:%S")} EXTRACT v2 {len(vids)} videos  features={len(FEATURES)} (v1 + {MEM})  '
      f'cache={os.path.abspath(a.cache)} ({"sparse" if a.sparse else "dense"})  memory={os.path.abspath(a.memory)}')
    t0 = time.time(); st = {}
    for k, (vd, cat, vid, tag, gp) in enumerate(vids, 1):
        r = extract_video_v2(vd, cat, vid, tag, gp, a, k, len(vids)); st[r] = st.get(r, 0) + 1
        P(f'  == {k}/{len(vids)} videos, elapsed {(time.time() - t0) / 60:.1f} min ==')
    P(f'EXTRACT v2 finished: {st}  ({(time.time() - t0) / 60:.1f} min)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--root', required=True); e.add_argument('--cache', required=True); e.add_argument('--memory', required=True)
    e.add_argument('--cpb_out', default='cdnet_runs'); e.add_argument('--work', required=True)
    e.add_argument('--split_from', default=''); e.add_argument('--sparse', type=int, default=0)
    e.add_argument('--frames_cache', default='', help='v1 dense cache folder, to check the rebuilt frame list (sparse caches)')
    e.add_argument('--n_frames', type=int, default=150); e.add_argument('--budget', type=float, default=160 * 120)
    e.add_argument('--only', default='')
    t = sub.add_parser('train')
    t.add_argument('--work', required=True)
    t.add_argument('--hidden', default='64,64'); t.add_argument('--lr', type=float, default=2e-3)
    t.add_argument('--batch', type=int, default=4096); t.add_argument('--wd', type=float, default=1e-5)
    t.add_argument('--epochs', type=int, default=30); t.add_argument('--patience', type=int, default=4)
    t.add_argument('--cap', type=int, default=40000)
    t.add_argument('--features', default='ALL,-A'); t.add_argument('--seeds', type=int, default=3)
    t.add_argument('--name', default=''); t.add_argument('--refit_all', type=int, default=1)
    a = ap.parse_args()
    if a.cmd == 'train':
        a.verbose = True
        if not os.path.exists(os.path.join(a.work, 'split.json')):
            raise SystemExit('split.json missing in --work (extract with --split_from <v1 work>\\split.json)')
        AM.cmd_train(a)
    else:
        cmd_extract(a)


if __name__ == '__main__':
    main()
