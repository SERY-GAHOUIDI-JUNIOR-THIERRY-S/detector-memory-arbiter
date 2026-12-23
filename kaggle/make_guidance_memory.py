#!/usr/bin/env python3
"""
make_guidance_memory.py -- ADE20K guidance on the BACKGROUND-INITIALISATION window (for the semantic-memory feature).
Inference only, no training.  Identical conventions to the v1 caches:
  * the paper's 12 ADE20K foreground classes (fixed 0-indexed MMSeg ids);
  * BGR frame passed straight to mmseg inference_model;
  * CDnet stored with the longest side capped at 320 px (as the v1 CDnet caches), LIMU at native 320x240.
Frames (no ground truth is read):
  CDnet  : K frames evenly spaced over the frames BEFORE the temporal ROI (= the CPB training window); PTZ skipped
  LIMU   : K frames evenly spaced over frames 0-399 (= the CPB training window)
(WallFlower and LASIESTA need nothing new: their v1 caches already cover the training window.)
Output per video:  <out_dir>/<cat>__<video>.npz  or  <out_dir>/<LIMUseq>.npz
  nums int32[K] | guid uint8[K,H,W] 0/255 | prob float16[K,H,W] max softmax over the 12 classes | meta json
Resumable: finished videos are skipped.
"""
import os, re, json, argparse
import numpy as np, cv2, torch
from mmseg.apis import init_model, inference_model
from mmseg.utils import register_all_modules

ADE20K_FG = {12: 'person', 20: 'car', 39: 'cushion', 41: 'box', 67: 'book', 76: 'boat', 80: 'bus', 83: 'truck',
             98: 'bottle', 102: 'van', 115: 'bag', 127: 'bicycle'}
FG_IDS = np.array(sorted(ADE20K_FG), np.int64)
CDNET_CATS = ['badWeather', 'baseline', 'cameraJitter', 'dynamicBackground', 'intermittentObjectMotion', 'lowFramerate',
              'nightVideos', 'shadow', 'thermal', 'turbulence']
LIMU_SEQS = ['CameraParameter', 'Intersection', 'LightSwitch']


def nums_in(d, ext=('.jpg', '.png')):
    out = {}
    for f in os.listdir(d):
        if f.lower().endswith(ext):
            m = re.findall(r'\d+', f)
            if m:
                out[int(m[-1])] = os.path.join(d, f)
    return out


def evenly(lst, k):
    if not lst:
        return []
    return sorted(set(lst[i] for i in np.linspace(0, len(lst) - 1, min(k, len(lst))).round().astype(int)))


def predict(model, bgr, max_dim):
    H, W = bgr.shape[:2]
    res = inference_model(model, bgr)
    pred = res.pred_sem_seg.data.squeeze().cpu().numpy()
    mask = np.isin(pred, FG_IDS).astype(np.uint8) * 255
    probs = torch.softmax(res.seg_logits.data.float(), dim=0)
    fg = probs[torch.as_tensor(FG_IDS, device=probs.device)].amax(0).cpu().numpy().astype(np.float32)
    if mask.shape != (H, W):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST); fg = cv2.resize(fg, (W, H))
    if max_dim:
        sc = max_dim / max(H, W)
        if sc < 1.0:
            nw, nh = int(round(W * sc)), int(round(H * sc))
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST); fg = cv2.resize(fg, (nw, nh))
    return mask, fg


def find_dir(root, name, ok):
    for d, dirs, files in os.walk(root, followlinks=True):
        if os.path.basename(d) == name and ok(d, files):
            return d
    return None


def jobs(a):
    J = []
    if a.cdnet_root:
        for c in CDNET_CATS:
            cd = os.path.join(a.cdnet_root, c)
            if not os.path.isdir(cd):
                print('missing category', c); continue
            for v in sorted(os.listdir(cd)):
                vd = os.path.join(cd, v)
                if not os.path.exists(os.path.join(vd, 'temporalROI.txt')):
                    continue
                r0 = int(open(os.path.join(vd, 'temporalROI.txt')).read().split()[0])
                idx = nums_in(os.path.join(vd, 'input'))
                pre = sorted(n for n in idx if n < r0)
                J.append((os.path.join(a.out_cdnet, f'{c}__{v}.npz'), idx, evenly(pre, a.k), 320, f'{c}/{v}'))
    if a.limu_root:
        for s in LIMU_SEQS:
            d = find_dir(a.limu_root, s, lambda d, f: any(x.lower().endswith('.jpg') for x in f))
            if d is None:
                print('LIMU sequence not found:', s); continue
            idx = nums_in(d, ('.jpg',))
            J.append((os.path.join(a.out_limu, f'{s}.npz'), idx, evenly(sorted(n for n in idx if n < 400), a.k), 0, s))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdnet_root', default=''); ap.add_argument('--limu_root', default='')
    ap.add_argument('--config', required=True); ap.add_argument('--ckpt', required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--out_cdnet', default='cdnet_memory'); ap.add_argument('--out_limu', default='limu_memory')
    ap.add_argument('--k', type=int, default=50, help='frames per video, evenly spaced over the training window')
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args()
    J = jobs(a)
    print(f'{len(J)} videos, {sum(len(j[2]) for j in J)} frames')
    if a.dry_run:
        for j in J[:5]:
            print(' ', j[4], len(j[2]), 'frames, e.g.', j[2][:3])
        return
    for o in (a.out_cdnet, a.out_limu):
        os.makedirs(o, exist_ok=True)
    register_all_modules(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = init_model(a.config, a.ckpt, device=dev); model.eval(); print('model loaded on', dev)
    for out, idx, frames, md, name in J:
        if os.path.exists(out) or not frames:
            print('[skip]', name); continue
        G, Pr, K = [], [], []
        with torch.no_grad():
            for n in frames:
                im = cv2.imread(idx[n])
                if im is None:
                    continue
                m, p = predict(model, im, md); G.append(m); Pr.append(p.astype(np.float16)); K.append(n)
        meta = json.dumps(dict(video=name, model=a.name, config=os.path.basename(a.config), ckpt=os.path.basename(a.ckpt),
                               frames='training window, evenly spaced', k=a.k, fg_ids=FG_IDS.tolist(), max_dim=md))
        np.savez_compressed(out + '.tmp.npz', nums=np.array(K, np.int32), guid=np.stack(G), prob=np.stack(Pr), meta=np.array(meta))
        os.replace(out + '.tmp.npz', out)
        print(f'[saved] {name}: {len(K)} frames  fg {100 * (np.stack(G) > 127).mean():.1f}%')


if __name__ == '__main__':
    main()
