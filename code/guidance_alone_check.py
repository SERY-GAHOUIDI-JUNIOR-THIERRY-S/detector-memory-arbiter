#!/usr/bin/env python3
"""Indicator only (no selection): guidance-alone per-frame F of Detic maps vs the v1 ADE20K caches on the target
scored frames covered by the ZBS detection run.  python guidance_alone_check.py <zbs_dets folder>"""
import sys, os, glob, gzip, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from pycocotools import mask as mask_util
import limu_metrics as LM, limu_eval as LE, lasiesta_cpb_eval as LCE
import paths as P

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = json.load(open(os.path.join(HERE, 'lvis_v1_names.json')))
P12 = set(NAMES.index(n) for n in json.load(open(os.path.join(HERE, 'lvis_paper12.json'))))
VARIANTS = {'Detic all LVIS, s>=0.5': (None, 0.5), 'Detic paper-12 (LVIS synonyms), s>=0.5': (P12, 0.5),
            'Detic paper-12, s>=0.3': (P12, 0.3)}
CACHES = {ds: {'DeepLabV3+': v['DL'], 'PSPNet': v['PSP']} for ds, v in P.CACHES.items()}   # ADE20K guidance caches (see paths.py)


def detmask(fr, keep, thr, shape):
    m = np.zeros((fr['h'], fr['w']), bool)
    for r, s, c in zip(fr['rle'], fr['scores'], fr['classes']):
        if s >= thr and (keep is None or int(c) in keep):
            m |= mask_util.decode(r).astype(bool)
    if m.shape != shape:
        m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m


def cnt(m, gt, valid):
    return (int((m & gt & valid).sum()), int((m & ~gt & valid).sum()), int((~m & gt & valid).sum()), bool((gt & valid).any()))


def main(dd):
    res = {}
    for p in sorted(glob.glob(os.path.join(dd, '*.pkl.gz'))):
        ds, seq = os.path.basename(p)[:-7].split('__', 1)
        if ds == 'wallflower' and seq == 'MovedObject':
            continue
        frames = [f for f in pickle.load(gzip.open(p, 'rb'))['frames'] if f['role'] == 'score']
        caches = {k: np.load(os.path.join(v, f'{seq}.npz')) for k, v in CACHES[ds].items()}
        cidx = {k: {int(n): i for i, n in enumerate(z['nums'])} for k, z in caches.items()}
        rows = {k: [] for k in list(VARIANTS) + list(caches)}
        if ds == 'limu':
            sq = LE.Seq(P.LIMU, seq)
        elif ds == 'lasiesta':
            gts = {LCE.num(q): q for q in glob.glob(os.path.join(P.LASIESTA, f'{seq}-GT', '*.png'))}
        for fr in frames:
            n = int(fr['n'])
            if ds == 'limu':
                if n not in sq.gts:
                    continue
                gt = np.asarray(sq.gt(n), bool); valid = np.ones_like(gt)
            elif ds == 'wallflower':
                g = cv2.imread(glob.glob(os.path.join(P.WALLFLOWER, seq, 'hand_segmented*'))[0], 0); gt = g > 127; valid = np.ones_like(gt)
            else:
                gt, valid = LCE.read_gt(gts.get(n, ''))
                if gt is None:
                    continue
            for k, (keep, thr) in VARIANTS.items():
                rows[k].append(cnt(detmask(fr, keep, thr, gt.shape), gt, valid))
            for k, z in caches.items():
                if n in cidx[k]:
                    g = z['guid'][cidx[k][n]] > 127
                    if g.shape != gt.shape:
                        g = cv2.resize(g.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    rows[k].append(cnt(g, gt, valid))
        res.setdefault(ds, {})[seq] = {k: (LM.metrics(v)['thesis_fg'] if ds != 'wallflower' else
                                          2 * v[0][0] / max(2 * v[0][0] + v[0][1] + v[0][2], 1)) for k, v in rows.items() if v}
        print(ds, seq, '  '.join(f'{k[:22]} {x:.3f}' for k, x in res[ds][seq].items()), flush=True)
    print('\nMEAN over sequences (guidance alone, per-frame F; WallFlower: F on the evaluated frame)')
    for ds, R in res.items():
        ks = list(next(iter(R.values())))
        print(f'  {ds:10s} ' + '  '.join(f'{k}: {np.mean([R[s][k] for s in R]):.3f}' for k in ks))
    json.dump(res, open(os.path.join(HERE, '..', 'runs', 'guidance_alone_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
