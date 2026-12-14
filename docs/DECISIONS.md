# Decision log

Every design choice in Squint, why it was made, what was rejected, and what actually happened.
Rules: a **Result** is filled only from a saved file in `results/`, never from expectation.
`pending` = not run yet. `not tested` = no run can test it; reasoning only.

| # | Stage | Decision | Choice | Status |
|---|---|---|---|---|
| 1 | 1 | Data source | torchvision GTSRB | done |
| 2 | 1 | Train/val split | by track, per class, ~20% val | done |
| 3 | 1 | Input size | 48x48 RGB | not tested |
| 4 | 1 | Normalization | train-split mean/std | done |
| 5 | 2 | Base augmentation | RandomAffine | pending |
| 6 | 2 | Class imbalance | plain CE, report macro-F1 | pending |
| 7 | 2 | Model | 3-block CNN, 291,659 params | partly done |
| 8 | 2 | Optimizer | Adam 1e-3, batch 128 | pending |
| 9 | 2 | Schedule, stopping | 25 epochs, cosine, best clean val | pending |
| 10 | 3 | Corruptions | blur, darkness, noise, occlusion | pending |
| 11 | 3 | Where corruptions apply | [0,1] tensor after resize, 8-bit round, before normalize | pending |
| 12 | 4 | What to fix | 2 largest mean drops on val | pending |
| 13 | 5 | Fix | p=0.5, one of the 2 chosen corruptions | pending |
| 14 | 6 | Statistics | paired bootstrap, 1,000 resamples | pending |
| 15 | 2 | Seeds | 42 required; 43, 44 if a run < 10 min | partly done |
| 16 | 6 | Test set use | once, at Stage 6 | pending |
| 17 | 0 | Compute | cuda, then mps, then cpu | done |
| 18 | 0 | Scope cuts | no notebook, no hyperparameter search | done |
| 19 | 0 | Python version | 3.12 | done |
| 20 | 1 | Preprocessing | resize once, cache uint8 arrays | done |
| 21 | 3 | Corrupted eval sets | deterministic per-image seeds, same tensor for both models | pending |
| 22 | 5 | Training corruption strength | continuous uniform over the severity 1-5 range | pending |
| 23 | 6 | Bootstrap unit for "mean over severities" | per-image mean over 5 severities, then resample images | pending |
| 24 | 6 | Multiple comparisons | verdicts only on the 3 headline metrics | pending |

---

### 1. Data source
- **Stage:** 1
- **Choice:** `torchvision.datasets.GTSRB`: 26,640 train, 12,630 test, 43 classes.
- **Why:** one-line download, enough data for a small CNN.
- **Rejected:** full 39,209-image training set (needs a custom loader).
- **Result:** download gave 26,640 training files and 12,630 test images, 43 classes (`results/split_summary.json`). Our own file listing matched torchvision's count (asserted in `src/data.py`).

### 2. Train/val split by track
- **Stage:** 1
- **Choice:** split by **track**, per class, about 20% of each class's tracks to val, at least 1 val track and 1 train track per class.
- **Why:** frames in a track are the same physical sign seconds apart. A random image split puts near-duplicates in train and val, so val accuracy would be inflated.
- **Rejected:** random image split.
- **Result:** file pattern `<class>/<track>_<frame>.ppm` held for every training file. Every track has exactly 30 frames. 712 train tracks (21,360 images), 176 val tracks (5,280 images), **0 tracks in both** (asserted, and tested in `tests/test_sanity.py`). Smallest classes (0, 19, 24, 27, 29, 32, 37, 39, 41, 42) have 5-6 tracks and get exactly 1 val track (30 images). Source: `results/split_summary.json`, `results/class_counts.csv`, `results/split.csv`.

### 3. Input size 48x48
- **Stage:** 1
- **Choice:** resize every image to 48x48 RGB.
- **Why:** keeps more sign detail than 32x32, still fast.
- **Rejected:** 32x32, 64x64.
- **Result:** not tested (no 32x32 or 64x64 run). Reasoning only. Side effect noted: GTSRB images are not square, so resizing slightly squashes some signs (listed as a limitation).

### 4. Normalization from the train split only
- **Stage:** 1
- **Choice:** per-channel mean/std computed on the 21,360 train-split images.
- **Why:** no information from val or test leaks into preprocessing.
- **Rejected:** ImageNet statistics.
- **Result:** mean (R, G, B) = (0.336, 0.308, 0.317), std = (0.274, 0.262, 0.267) (`results/norm_stats.json`). These are much darker than ImageNet's means (0.485, 0.456, 0.406), so ImageNet stats would have been a poor fit for this data.

### 5. Base augmentation (both models)
- **Stage:** 2
- **Choice:** RandomAffine: rotate up to 10 deg, translate up to 10%, scale 0.9-1.1.
- **Why:** mimics imperfect framing by the sign detector.
- **Rejected:** flips (turn "keep left" into "keep right"); color jitter (would quietly give the baseline brightness robustness and blur the experiment).
- **Result:** pending.

### 6. Class imbalance
- **Stage:** 2
- **Choice:** plain cross-entropy; report macro-F1 and per-class recall.
- **Why:** simplest; the metrics expose weak classes.
- **Rejected:** weighted loss, oversampling.
- **Result:** imbalance confirmed: 120 to 1,200 training images per class, a 10x ratio (`results/class_counts.csv`). Effect on metrics pending.

### 7. Model
- **Stage:** 2
- **Choice:** 3-block CNN from scratch (spec section 4).
- **Why:** every layer is explainable.
- **Rejected:** pretrained ResNet.
- **Result:** parameter count 291,659, output shape (batch, 43), both asserted in `tests/test_sanity.py`. Accuracy pending.

### 8. Optimizer
- **Stage:** 2
- **Choice:** Adam, lr 1e-3, batch 128.
- **Why:** works with little tuning.
- **Rejected:** SGD with momentum.
- **Result:** pending.

### 9. Schedule and stopping
- **Stage:** 2
- **Choice:** fixed 25 epochs, cosine LR decay, keep checkpoint with best clean val accuracy.
- **Why:** both models get the identical budget.
- **Rejected:** early stopping (gives the two models different epoch counts).
- **Result:** pending.

### 10. Corruptions
- **Stage:** 3
- **Choice:** Gaussian blur, darkness, Gaussian noise, square occlusion; severity 1-5 (values in `configs/default.yaml`).
- **Why:** stand in for focus/motion softness, night, sensor noise, blocked signs.
- **Rejected:** fog (hard to model credibly in the time).
- **Result:** pending. Observation from Stage 1: some training images are already very dark (e.g. classes 20, 34 in `results/figures/sample_grid.png`), so "darkness" is partly present in clean data.

### 11. Where corruptions apply
- **Stage:** 3
- **Choice:** on the [0,1] tensor after resize, rounded to 8-bit, before normalize.
- **Why:** same severity means the same thing for every image, whatever its original size.
- **Rejected:** corrupting at native resolution.
- **Result:** pending.

### 12. Choosing what to fix
- **Stage:** 4
- **Choice:** the 2 corruptions with the largest mean accuracy drop **on validation**.
- **Why:** the test set never influences a choice.
- **Rejected:** picking from test results.
- **Result:** pending.

### 13. Fix
- **Stage:** 5
- **Choice:** with p=0.5, apply one of the 2 chosen corruptions at a random strength.
- **Why:** half of training stays clean; the 2 untargeted corruptions stay unseen, to check transfer.
- **Rejected:** corrupting every image; training on all 4 corruptions.
- **Result:** pending.

### 14. Statistics
- **Stage:** 6
- **Choice:** paired bootstrap, 1,000 resamples, 95% CI on (augmented minus baseline).
- **Why:** both models see the same images, so test the difference directly.
- **Rejected:** checking whether two separate CIs overlap.
- **Result:** pending. Sanity test: a model against itself gives exactly 0 (`tests/test_sanity.py`).

### 15. Seeds
- **Stage:** 2
- **Choice:** seed 42 required; 43 and 44 only if a run takes under 10 minutes; extra seeds run for **both** models.
- **Why:** the bootstrap covers test-sampling noise, not training randomness.
- **Rejected:** always 3 seeds.
- **Result:** 1-epoch smoke test took 14.7 s on mps, so 25 epochs is about 6 min, under 10 min: extra seeds are allowed if time permits. Seeding is reproducible: the full run's epoch 1 matched the smoke test's epoch 1 exactly (train loss 2.0271, val acc 0.6155, `results/baseline_seed42_log.txt`).

### 16. Test set use
- **Stage:** 6
- **Choice:** evaluate on test once, at Stage 6, for both frozen models.
- **Why:** no tuning on test.
- **Rejected:** test evaluation during Stage 3.
- **Result:** pending.

### 17. Compute
- **Stage:** 0
- **Choice:** auto-detect cuda, then mps, then cpu (`get_device` in `src/data.py`).
- **Why:** runs on a laptop or Colab without edits.
- **Rejected:** requiring a GPU.
- **Result:** Apple M2 (8 GB), device = mps.

### 18. Scope cuts
- **Stage:** 0
- **Choice:** no notebook, no hyperparameter search.
- **Why:** deadline.
- **Result:** not tested (scope choice).

### 19. Python 3.12 (new)
- **Stage:** 0
- **Choice:** Python 3.12.5 instead of the spec's 3.11.
- **Why:** 3.12 was already installed and PyTorch supports it; installing 3.11 would cost time for no benefit.
- **Rejected:** installing 3.11.
- **Result:** torch 2.15.0, torchvision 0.29.2 installed and working on mps.

### 20. Resize once and cache (new)
- **Stage:** 1
- **Choice:** decode and resize every image to 48x48 once, save as uint8 numpy arrays in `data/cache/`. Training reads from memory.
- **Why:** decoding ~39k PPM files every epoch on an 8 GB laptop would make the disk, not the model, the bottleneck. This changes speed only, not the method.
- **Rejected:** decode + resize inside every epoch.
- **Result:** caching took ~44 s once; an epoch then takes ~12-15 s on mps (`results/baseline_seed42_log.txt`).

### 21. Corrupted evaluation sets (new)
- **Stage:** 3
- **Choice:** each corrupted condition is generated in memory from the cached images with a per-image seed from (corruption, severity, image index), using `zlib.crc32` (Python's `hash()` changes per process). Both models are scored on the same tensor.
- **Why:** guarantees both models see identical corrupted images. Saving 20 corrupted copies of test to disk (~1.7 GB) was not possible with ~9 GB free.
- **Rejected:** per-batch random corruption at eval time; saving every corrupted set to disk.
- **Result:** reproducibility tested: generating the same condition twice gives identical bytes (`tests/test_sanity.py`). Rest pending.

### 22. Continuous training corruption strength (new)
- **Stage:** 5
- **Choice:** in augmented training, the corruption strength is drawn uniformly from the continuous range covered by severities 1-5 (e.g. blur sigma in [0.5, 3.0], darkness multiplier in [0.1, 0.7]).
- **Why:** the model cannot memorize the 5 exact evaluation levels; evaluation at the 5 fixed levels then checks a range, not 5 memorized settings.
- **Rejected:** picking a whole severity level 1-5.
- **Result:** pending.

### 23. Bootstrap unit for "mean over severities" (new)
- **Stage:** 6
- **Choice:** for "mean accuracy over severities 1-5", each test image gets one score (fraction of its 5 corrupted versions classified correctly). Then resample images.
- **Why:** the image stays the unit, so the comparison stays paired and the 5 versions of one image are not treated as independent.
- **Rejected:** resampling (image, severity) pairs independently.
- **Result:** pending.

### 24. Multiple comparisons (new)
- **Stage:** 6
- **Choice:** gain/loss verdicts only on the 3 headline metrics fixed in advance; the other 18 conditions are reported as exploratory.
- **Why:** with 21 intervals at 95%, about 1 can look significant by chance.
- **Rejected:** Bonferroni or other corrections (more machinery than needed when claims are limited to 3 pre-chosen metrics).
- **Result:** pending.
