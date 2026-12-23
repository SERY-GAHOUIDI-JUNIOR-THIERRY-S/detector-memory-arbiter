#!/usr/bin/env python3
"""
Turn cached Detic detections (detic_dets/*.pkl.gz from v2_detic_guidance_kaggle.ipynb, or zbs_dets/*.pkl.gz from the
ZBS run) into guidance caches in the v1 format, so the arbiter code can use them unchanged:
   nums int32[N] | guid uint8[N,H,W] 0/255 | prob float16[N,H,W] | meta json
prob(p) = highest detection score among the kept instances whose mask covers p (0 if none);  guid = prob >= --thr.
Kept instances: score >= --min_score and class in the chosen set (--classes all | <json file with LVIS ids or names>).
The class set and thresholds are chosen on CDnet only (source domain), then frozen for the targets.
Size: --max_dim 320 for CDnet (= the v1 CDnet caches); targets at native size (default 0).
Several pkl.gz files of the same sequence (e.g. ZBS run + 'prev' frames) are merged.

python detic_to_guidance.py --dets detic_dets zbs_dets --out caches_detic/cdnet --dataset cdnet --max_dim 320
python detic_to_guidance.py --dets detic_dets zbs_dets --out caches_detic/limu  --dataset limu
"""
import os, glob, gzip, pickle, json, argparse
import numpy as np, cv2
try:
    from pycocotools import mask as mask_util
    def rle_decode(r):
        return mask_util.decode(r)
except ImportError:                     # pure-numpy fallback (same result as pycocotools)
    mask_util = None

    def rle_decode(r):
        """Decode a COCO compressed RLE {'size': [h, w], 'counts': bytes} to a uint8 mask (column-major runs)."""
        h, w = r['size']; s = r['counts']
        s = s.decode('ascii') if isinstance(s, (bytes, bytearray)) else s
        cnts, p = [], 0
        while p < len(s):
            x, k, more = 0, 0, 1
            while more:
                c = ord(s[p]) - 48
                x |= (c & 0x1f) << (5 * k)
                more = c & 0x20
                p += 1; k += 1
                if not more and (c & 0x10):
                    x |= -1 << (5 * k)
            if len(cnts) > 2:
                x += cnts[-2]
            cnts.append(x)
        vals = np.repeat(np.arange(len(cnts), dtype=np.int64) % 2, cnts).astype(np.uint8)
        m = np.zeros(h * w, np.uint8); m[:len(vals)] = vals
        return m.reshape(w, h).T


class _CompatUnpickler(pickle.Unpickler):
    """Reads detection files written on Kaggle (numpy 2, torch) with any numpy and without torch."""
    def find_class(self, module, name):
        if module.startswith('torch'):
            return str                                   # only torch.__version__ (a str subclass) is stored
        if module.startswith('numpy._core') and not hasattr(np, '_core'):
            module = 'numpy.core' + module[len('numpy._core'):]
        return super().find_class(module, name)


def load_dets(path):
    with gzip.open(path, 'rb') as f:
        return _CompatUnpickler(f).load()


def class_set(spec, names):
    if spec == 'all':
        return None
    v = json.load(open(spec))
    ids = set()
    for x in v:
        if isinstance(x, int):
            ids.add(x)
        elif names is not None and x in names:
            ids.add(names.index(x))
        else:
            raise SystemExit(f'unknown class {x!r} (give LVIS ids, or names with --names detic_classes.json)')
    return ids


def to_map(fr, keep_ids, min_score, max_dim):
    h, w = fr['h'], fr['w']
    prob = np.zeros((h, w), np.float32)
    for r, s, c in zip(fr['rle'], fr['scores'], fr['classes']):
        if s < min_score or (keep_ids is not None and int(c) not in keep_ids):
            continue
        m = rle_decode(r).astype(bool)
        prob[m] = np.maximum(prob[m], s)
    if max_dim:
        sc = max_dim / max(h, w)
        if sc < 1.0:
            prob = cv2.resize(prob, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_LINEAR)
    return prob


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dets', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--dataset', required=True, help='cdnet | limu | wallflower | lasiesta (file prefix)')
    ap.add_argument('--classes', default='all'); ap.add_argument('--names', default=None)
    ap.add_argument('--min_score', type=float, default=0.3); ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--max_dim', type=int, default=0); ap.add_argument('--roles', default='init,prev,score')
    a = ap.parse_args()
    names = json.load(open(a.names)) if a.names else None
    keep = class_set(a.classes, names); roles = set(a.roles.split(','))
    os.makedirs(a.out, exist_ok=True)
    files = {}
    for d in a.dets:
        for p in glob.glob(os.path.join(d, f'{a.dataset}__*.pkl.gz')):
            files.setdefault(os.path.basename(p)[len(a.dataset) + 2:-7], []).append(p)
    for seq, ps in sorted(files.items()):
        frames = {}
        for p in ps:
            if True:
                for fr in load_dets(p)['frames']:
                    if fr['role'] in roles:
                        frames[int(fr['n'])] = fr
        nums = sorted(frames)
        P = np.stack([to_map(frames[n], keep, a.min_score, a.max_dim) for n in nums])
        G = ((P >= a.thr) * 255).astype(np.uint8)
        meta = json.dumps(dict(sequence=seq, model='Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size (LVIS)', classes=a.classes,
                               min_score=a.min_score, thr=a.thr, max_dim=a.max_dim, prob='max instance score covering the pixel',
                               sources=[os.path.basename(p) for p in ps]))
        out = os.path.join(a.out, f'{seq}.npz')
        np.savez_compressed(out, nums=np.array(nums, np.int32), guid=G, prob=P.astype(np.float16), meta=np.array(meta))
        print(f'{seq:45s} {len(nums):5d} frames  {P.shape[1]}x{P.shape[2]}  fg {100 * (G > 0).mean():5.1f}%')


if __name__ == '__main__':
    main()
