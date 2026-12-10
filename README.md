# Detector guidance and semantic memory for a learned disputed-pixel arbiter

Code, frozen models and per-frame results for the letter *"Detector Guidance and Semantic Memory for a Learned
Disputed-Pixel Arbiter in Cross-Scene Foreground Segmentation"* (S. G. J. Thierry, T. Shoukat, Z. Chen).

This repository extends the learned disputed-pixel arbiter of the companion repository
[disputed-pixel-arbitration](https://github.com/SERY-GAHOUIDI-JUNIOR-THIERRY-S/disputed-pixel-arbitration).
The arbiter architecture, training recipe, CDnet2014 split and selection rule are unchanged. Three things are new:

1. **Detector guidance.** The ADE20K segmenters are replaced by the open-vocabulary detector Detic (Swin-B, LVIS),
   restricted to the twelve foreground classes of the companion work through a class list fixed before any
   evaluation (`code/lvis_paper12.json`, 30 LVIS names).
2. **Semantic memory.** Three features computed from the guidance on 50 frames of each sequence's
   background-initialisation window: the mean guidance probability, the foreground frequency, and the current
   guidance minus its mean. The arbiter input grows from 25 to 28 features (6,081 weights).
3. **Agreed-pixel diagnostic.** A go/no-go test, with a rule fixed in advance, of whether the arbiter should also
   decide pixels on which both inputs agree (result: no, twice).

The models are trained and selected on CDnet2014 only and evaluated once, frozen, on LIMU, WallFlower and LASIESTA.
The manuscript is under review; a citation will be added here after publication.

## Main result (per-frame F, frozen, unseen datasets)

| Arbiter variant | LIMU | WallFlower | LASIESTA | Mean |
|---|---|---|---|---|
| DeepLabV3+ guidance (companion work) | 0.767 | 0.834 | 0.865 | 0.822 |
| DeepLabV3+ + memory | 0.774 | 0.824 | 0.866 | 0.821 |
| PSPNet + memory | 0.783 | 0.800 | 0.899 | 0.828 |
| Detic | 0.775 | 0.872 | 0.918 | 0.855 |
| **Detic + memory (main model)** | **0.790** | **0.886** | **0.927** | **0.868** |
| ZBS (same detector), for reference | 0.777 | 0.718 | 0.905 | 0.800 |

## Contents

| Folder | What it holds |
|---|---|
| `code/` | The extension (`arbiter_v2.py`, `apply_arbiter_v2.py`, `detic_to_guidance.py`, the agreed-pixel diagnostic `diag_*.py`, `stats_v2.py`, `stats_all.py`, `summary_table.py`) and, **unchanged**, the modules of the companion repository it builds on (CPB, framework, `arbiter_mlp.py`, `apply_arbiter.py`, evaluation and statistics), so that this repository runs on its own |
| `kaggle/` | The two GPU notebooks: Detic detections (`v2_detic_guidance_kaggle.ipynb`, `detic_detect.py`) and the ADE20K guidance on the memory frames (`v2_memory_guidance_kaggle.ipynb`, `make_guidance_memory.py`) |
| `models/` | The four frozen arbiters (`*_final.npz` + `.json` with features, threshold and normalisation), and the train-only models used for selection |
| `results/target_runs/` | Per-frame counts (TP, FP, FN per scored frame) and logs of every frozen target run (4 variants × 3 datasets) |
| `results/stats/` | Statistical tests of the main model against every compared method (`stats_all_main.json`) and per-sequence F |
| `results/cdnet_validation/` | CDnet2014 training and validation logs (selection set, per-video results) |
| `results/agreed_pixel_diagnostic/` | The go/no-go result (`CDNET_GO_NO_GO.md`) and the target-side analysis (analysis only) |

Frozen models and thresholds:

| Variant | Folder | Inputs | Threshold τ |
|---|---|---|---|
| Detic + memory (main) | `models/detic_memory/` | 28 | 0.75 |
| Detic | `models/detic/` | 25 | 0.90 |
| DeepLabV3+ + memory | `models/deeplabv3plus_memory/` | 28 | 0.60 |
| PSPNet + memory | `models/pspnet_memory/` | 28 | 0.65 |

## Installation

Python 3.10 or newer.

```
pip install -r requirements.txt
```

`pycocotools` is optional (`detic_to_guidance.py` has a pure-NumPy fallback). Detic itself is only needed to recompute
the detections; the notebooks in `kaggle/` install it on a Kaggle GPU.

## Quick check without any dataset

From `code/`:

```
python summary_table.py
```

prints the table above from the per-frame counts in `results/target_runs/`.

The statistical tests against all compared methods (Table II of the letter) also need the per-frame results of the
compared methods, which are in the companion repository:

```
git clone https://github.com/SERY-GAHOUIDI-JUNIOR-THIERRY-S/disputed-pixel-arbitration
DPA_RESULTS=../../disputed-pixel-arbitration/results python stats_all.py        (Linux / macOS)
$env:DPA_RESULTS="..\..\disputed-pixel-arbitration\results"; python stats_all.py   (Windows PowerShell)
```

This rewrites `results/stats/stats_all_main.json`; the output is identical to the stored file.

## Reproducing the results

Datasets, folders and the CDnet2014 runs of the companion work (CPB models, split) are set up as described in the
companion README. All commands run from `code/`.

**1. Detic detections (GPU).** Run `kaggle/v2_detic_guidance_kaggle.ipynb` (about 2 h on a T4, 17,367 frames). It
writes `detic_dets/*.pkl.gz` for the CDnet2014 training, previous-guided and memory frames and for the LIMU and
WallFlower frames. LASIESTA uses the detections of the ZBS run of the companion work.

**2. Guidance caches with the fixed class list.**

```
python detic_to_guidance.py --dets detic_dets zbs_dets --out ../caches_detic/cdnet --dataset cdnet --max_dim 320 --classes lvis_paper12.json --names lvis_v1_names.json
python detic_to_guidance.py --dets detic_dets zbs_dets --out ../caches_detic/limu  --dataset limu  --classes lvis_paper12.json --names lvis_v1_names.json
```

(and likewise for `wallflower` and `lasiesta`). Kept instances: score ≥ 0.3; foreground mask: score ≥ 0.5.

**3. Memory guidance for the ADE20K variants (GPU).** `kaggle/v2_memory_guidance_kaggle.ipynb` computes DeepLabV3+ and
PSPNet guidance on the 50 memory frames of each CDnet2014 video and LIMU sequence.

**4. CDnet2014 extraction and training (CPU).**

```
python -u arbiter_v2.py extract --root <CDnet2014> --cache <guidance cache> --memory <memory cache> --cpb_out <cdnet_runs> --work <work folder> --split_from <companion work folder>/split.json [--sparse 1 --frames_cache <companion DeepLabV3+ cache>]
python -u arbiter_v2.py train --work <work folder> --features ALL,-A --name detic_mem
```

`--features ALL,-A` = the 25 features of the companion work + the 3 memory features; `ALL,-A,-M` = without memory.
`--sparse 1` is used for the Detic caches. The selection rule (highest CDnet validation F) chose Detic + memory.

**5. Frozen evaluation on the target datasets.** Same arguments as `apply_arbiter.py` in the companion README, plus
`--memory <folder of per-sequence guidance caches for the memory window>`:

```
python -u apply_arbiter_v2.py limu --limu <LIMU> --guid ../caches_detic/limu --memory ../caches_detic/limu_memory --model ../models/detic_memory/mlp_detic_mem_final.npz --json ../models/detic_memory/mlp_detic_mem_final.json --out ../runs/limu_detic_mem --breakdown
```

and likewise `wallflower` (`--wf`) and `lasiesta` (`--lasiesta`, `--cpb_out`). The memory of each sequence is computed
from its own CPB training window (LIMU: frames 0–399; WallFlower: official training window; LASIESTA: rule-A window).

**6. Statistics.** `python stats_v2.py --runs <your run folder>` or `python stats_all.py` as above.

**7. Agreed-pixel diagnostic (CDnet2014 validation).** `diag_cdnet.py` (arbiters of the companion work) and
`diag_cdnet_v2.py` (single re-run with Detic + memory), summarised with `diag_summary.py`; see the header of each script.

## Licence

Code: MIT licence (see `LICENSE`). The datasets, Detic, the ADE20K networks and the third-party methods keep their own
licences and are not redistributed here.

## Contact

Zhe Chen (corresponding author), zhechen@nuaa.edu.cn, College of Computer Science and Technology,
Nanjing University of Aeronautics and Astronautics.
