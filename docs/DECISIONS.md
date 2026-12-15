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
| 5 | 2 | Base augmentation | RandomAffine | not tested alone |
| 6 | 2 | Class imbalance | plain CE, report macro-F1 | done |
| 7 | 2 | Model | 3-block CNN, 291,659 params | done |
| 8 | 2 | Optimizer | Adam 1e-3, batch 128 | done |
| 9 | 2 | Schedule, stopping | 25 epochs, cosine, best clean val | done |
| 10 | 3 | Corruptions | blur, darkness, noise, occlusion | done |
| 11 | 3 | Where corruptions apply | [0,1] tensor after resize, 8-bit round, before normalize | done |
| 12 | 4 | What to fix | 2 largest mean drops on val | done: noise, occlusion |
| 13 | 5 | Fix | p=0.5, one of the 2 chosen corruptions | done |
| 14 | 6 | Statistics | paired bootstrap, 1,000 resamples | done |
| 15 | 2 | Seeds | 42 required; 43, 44 if a run < 10 min | done: 3 seeds |
| 16 | 6 | Test set use | once, at Stage 6 | done (see 26) |
| 17 | 0 | Compute | cuda, then mps, then cpu | done |
| 18 | 0 | Scope cuts | no notebook, no hyperparameter search | done |
| 19 | 0 | Python version | 3.12 | done |
| 20 | 1 | Preprocessing | resize once, cache uint8 arrays | done |
| 21 | 3 | Corrupted eval sets | deterministic per-image seeds, same tensor for both models | done |
| 22 | 5 | Training corruption strength | continuous uniform over the severity 1-5 range | done (val) |
| 23 | 6 | Bootstrap unit for "mean over severities" | per-image mean over 5 severities, then resample images | done |
| 24 | 6 | Multiple comparisons | verdicts only on the 3 headline metrics | done |
| 25 | 2 | Stage 2 gate below 95% | debug, then label smoothing 0.1 for both models | done |
| 26 | 6 | Test evaluation crashed (out of memory) | chunk corruption generation, rerun identically | done |
| 27 | follow-up | F1: is BatchNorm the cause of the clean cost? | recompute BN stats on clean train images | done: no |
| 28 | follow-up | F2: gentler fix | train strengths over severities 1-3 only | done |
| 29 | follow-up | F3: test CIs over pseudo-tracks | cluster near-duplicate test frames, bootstrap clusters | done |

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
- **Result:** not tested in isolation (no run without it). The baseline with it still reached 99.2% train vs 94.0% best val, so it did not prevent a train/val gap (`results/baseline_seed42_history.csv`).

### 6. Class imbalance
- **Stage:** 2
- **Choice:** plain cross-entropy; report macro-F1 and per-class recall.
- **Why:** simplest; the metrics expose weak classes.
- **Rejected:** weighted loss, oversampling.
- **Result:** imbalance confirmed: 120 to 1,200 training images per class, a 10x ratio (`results/class_counts.csv`). Clean test, seed 42: baseline accuracy 94.50% vs macro-F1 0.922; augmented 87.89% vs 0.809 (`results/test_accuracy_all_seeds.csv`). Macro-F1 sits below accuracy for both and the gap widens for the augmented model, so per-class errors are uneven and weighted toward some classes. Weighted loss was not run.

### 7. Model
- **Stage:** 2
- **Choice:** 3-block CNN from scratch (spec section 4).
- **Why:** every layer is explainable.
- **Rejected:** pretrained ResNet.
- **Result:** parameter count 291,659, output shape (batch, 43), both asserted in `tests/test_sanity.py`. Baseline seed 42: best clean val accuracy **94.0%** (epoch 21), final train accuracy 99.2% (`results/baseline_seed42_train_summary.json`). Below the spec's 95% gate; see decision 25.

### 8. Optimizer
- **Stage:** 2
- **Choice:** Adam, lr 1e-3, batch 128.
- **Why:** works with little tuning.
- **Rejected:** SGD with momentum.
- **Result:** trained stably with no tuning: train loss fell from 2.03 (epoch 1) to 0.028 (epoch 25), val accuracy from 61.6% to a best of 94.0% (`results/baseline_seed42_history.csv`). SGD not tested.

### 9. Schedule and stopping
- **Stage:** 2
- **Choice:** fixed 25 epochs, cosine LR decay, keep checkpoint with best clean val accuracy.
- **Why:** both models get the identical budget.
- **Rejected:** early stopping (gives the two models different epoch counts).
- **Result:** best clean val accuracy came at epoch 21 of 25 (94.0%); epochs 22-25 stayed at 93.4-93.5%. Val loss was lowest in the low-LR phase (0.259 at epoch 21), so the cosine tail helped. Train/val gap at the end: 99.2% vs 93.5% (`results/baseline_seed42_history.csv`, `results/figures/baseline_seed42_curves.png`).

### 10. Corruptions
- **Stage:** 3
- **Choice:** Gaussian blur, darkness, Gaussian noise, square occlusion; severity 1-5 (values in `configs/default.yaml`).
- **Why:** stand in for focus/motion softness, night, sensor noise, blocked signs.
- **Rejected:** fog (hard to model credibly in the time).
- **Result:** all four break the baseline, in a clear order. Mean val accuracy over severities 1-5 (clean 95.64%): noise 47.5%, occlusion 59.8%, darkness 73.6%, blur 78.2%. Noise is the harshest: severity 2 (std 0.05, barely visible) already drops val accuracy to 65.2% (`results/val_accuracy_baseline_seed42.csv`, `results/figures/val_severity_baseline_seed42.png`, examples in `results/figures/corruption_examples.png`). Some clean images are already very dark (classes 20, 34 in `results/figures/sample_grid.png`), so darkness is partly present in clean data.

### 11. Where corruptions apply
- **Stage:** 3
- **Choice:** on the [0,1] tensor after resize, rounded to 8-bit, before normalize.
- **Why:** same severity means the same thing for every image, whatever its original size.
- **Rejected:** corrupting at native resolution.
- **Result:** implemented in `src/corruptions.py` (`corrupt_set` and the training pipeline in `src/data.py`). Pixels stay in [0,1] and are stored as uint8, asserted in `tests/test_sanity.py`. No alternative order was run, so the benefit is reasoning only.

### 12. Choosing what to fix
- **Stage:** 4
- **Choice:** the 2 corruptions with the largest mean accuracy drop **on validation**.
- **Why:** the test set never influences a choice.
- **Rejected:** picking from test results.
- **Result:** **noise (mean drop 48.1 points) and occlusion (35.8)** chosen; darkness (22.1) and blur (17.5) left unseen for the transfer check (`results/val_drops_baseline_seed42.csv`, `results/diagnosis.md`). Test set not touched.

### 13. Fix
- **Stage:** 5
- **Choice:** with p=0.5, apply one of the 2 chosen corruptions at a random strength.
- **Why:** half of training stays clean; the 2 untargeted corruptions stay unseen, to check transfer.
- **Rejected:** corrupting every image; training on all 4 corruptions.
- **Result (validation, seed 42):** `augmented_seed42` best clean val accuracy **88.8%** (epoch 24) vs 95.6% for the baseline: **-6.8 points clean**. Mean val accuracy over severities 1-5: noise 47.5% -> 80.7% (**+33.1**), occlusion 59.8% -> 69.6% (**+9.7**); unseen corruptions got worse: darkness 73.6% -> 65.3% (-8.3), blur 78.2% -> 74.4% (-3.8). At the extremes: noise 5 16.7% -> 71.0%, occlusion 5 18.9% -> 47.0% (`results/val_accuracy_baseline_seed42_augmented_seed42.csv`). Final train accuracy (half the images corrupted) only 91.4% vs 99.5%, and val accuracy was nearly flat over the last 5 epochs (88.5-88.8%) (`results/augmented_seed42_history.csv`): the small model trades clean accuracy for robustness rather than being clearly undertrained. Hypothesis at the time: BatchNorm running statistics averaged over clean and heavily corrupted batches. Later tested and rejected (decision 27). Decision after seeing val: keep the fix exactly as designed (no second tuning round); train seeds 43 and 44 for both models before the test evaluation (decision 15).
- **Result (test, all 3 seeds):** headline verdicts identical on every seed. Clean: **loss**, -5.7 points on average (seed range -5.0 to -6.6). Noise mean sev 1-5: **gain**, +34.0 (+32.4 to +35.7). Occlusion mean sev 1-5: **gain**, +11.4 (+11.1 to +12.0). Seed 42: clean 94.50% -> 87.89% (-6.61, CI [-7.09, -6.13]); noise mean 45.62% -> 79.60% (+33.98, CI [+33.40, +34.60]); occlusion mean 58.16% -> 69.21% (+11.05, CI [+10.62, +11.50]). Unseen corruptions (exploratory): darkness -6.4 points on average, blur -2.7. Clean macro-F1 dropped more than accuracy (seed 42: 0.922 -> 0.809), so the clean cost falls harder on some classes. Sources: `results/test_bootstrap_baseline_seed4{2,3,4}_augmented_seed4{2,3,4}.csv`, `results/test_seed_summary.csv`, `results/test_accuracy_all_seeds.csv`.

### 14. Statistics
- **Stage:** 6
- **Choice:** paired bootstrap, 1,000 resamples, 95% CI on (augmented minus baseline).
- **Why:** both models see the same images, so test the difference directly.
- **Rejected:** checking whether two separate CIs overlap.
- **Result:** sanity test passes (a model against itself gives exactly 0). On test, the 95% CI half-width of a headline difference is about 0.3-0.6 points, while the same difference varies by up to 1.6 points across seeds (clean: -5.0 to -6.6) (`results/test_seed_summary.csv`). So the bootstrap captures test-sampling noise but understates total uncertainty; training randomness and correlated test frames (decision 25) are not in it. Decision 29 later quantified the correlated-frames part: pseudo-track CIs on test are 3-8x wider. The headline verdicts do not depend on this: every gain/loss is far from 0 on every seed.

### 15. Seeds
- **Stage:** 2
- **Choice:** seed 42 required; 43 and 44 only if a run takes under 10 minutes; extra seeds run for **both** models.
- **Why:** the bootstrap covers test-sampling noise, not training randomness.
- **Rejected:** always 3 seeds.
- **Result:** all 3 seeds run for both models (each run about 4-5 min). Best clean val accuracy: baseline 95.6 / 94.9 / 95.5%, augmented 88.8 / 88.9 / 88.9% (seeds 42 / 43 / 44, `results/*_train_summary.json`). The 95% val gate of Stage 2 was checked on seed 42 only; seed 43 lands at 94.9%. 1-epoch smoke test took 14.7 s on mps, so 25 epochs is about 6 min, under 10 min: extra seeds are allowed if time permits. Seeding is reproducible: the full run's epoch 1 matched the smoke test's epoch 1 exactly (train loss 2.0271, val acc 0.6155, `results/baseline_seed42_log.txt`).

### 16. Test set use
- **Stage:** 6
- **Choice:** evaluate on test once, at Stage 6, for both frozen models.
- **Why:** no tuning on test.
- **Rejected:** test evaluation during Stage 3.
- **Result:** all 6 models were frozen and committed (commit `c6523f9`, "Freeze all models before test evaluation") before test was touched. Test was evaluated in one run with `--final` (`results/test_eval_log.txt`); see decision 26 for one crash and identical rerun. No choice was made after seeing test numbers.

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
- **Result:** reproducibility tested: generating the same condition twice gives identical bytes (`tests/test_sanity.py`). Val evaluation of 21 conditions saved per-image predictions in `results/val_predictions_baseline_seed42.npz`.

### 22. Continuous training corruption strength (new)
- **Stage:** 5
- **Choice:** in augmented training, the corruption strength is drawn uniformly from the continuous range covered by severities 1-5 (e.g. blur sigma in [0.5, 3.0], darkness multiplier in [0.1, 0.7]).
- **Why:** the model cannot memorize the 5 exact evaluation levels; evaluation at the 5 fixed levels then checks a range, not 5 memorized settings.
- **Rejected:** picking a whole severity level 1-5.
- **Result:** no discrete-level run to compare against, so the choice itself is not tested. The augmented model's gains hold across all 5 evaluation levels for noise (+21 to +54 points at severities 2-5), not only at a few (`results/val_accuracy_baseline_seed42_augmented_seed42.csv`).

### 23. Bootstrap unit for "mean over severities" (new)
- **Stage:** 6
- **Choice:** for "mean accuracy over severities 1-5", each test image gets one score (fraction of its 5 corrupted versions classified correctly). Then resample images.
- **Why:** the image stays the unit, so the comparison stays paired and the 5 versions of one image are not treated as independent.
- **Rejected:** resampling (image, severity) pairs independently.
- **Result:** implemented in `src/stats.py` (`main`). Noise mean CI half-width on test is about 0.6 points with 12,630 images (`results/test_seed_summary.csv`). The independent-pairs alternative was not run.

### 24. Multiple comparisons (new)
- **Stage:** 6
- **Choice:** gain/loss verdicts only on the 3 headline metrics fixed in advance; the other 18 conditions are reported as exploratory.
- **Why:** with 21 intervals at 95%, about 1 can look significant by chance.
- **Rejected:** Bonferroni or other corrections (more machinery than needed when claims are limited to 3 pre-chosen metrics).
- **Result:** verdicts are stated only for clean, noise mean and occlusion mean; all other rows are labeled `exploratory` in `results/test_bootstrap_*.csv`. Three exploratory rows flipped between seeds (blur 4, noise 1, occlusion 2), all with differences under 2 points, which is the kind of row this rule protects against (`results/test_seed_summary.csv`).

### 25. Stage 2 gate below 95%: debug, then label smoothing (new)
- **Stage:** 2
- **Choice:** the first baseline reached 94.0% best clean val accuracy, under the spec's 95% gate. After debugging found no bug, the user chose to try to raise accuracy with a fixed budget of at most 3 tries, selected on clean val only, applied to both models. Adopted: **cross-entropy with label smoothing 0.1** (`configs/default.yaml`, `train.label_smoothing`).
- **Why:**
  - Debugging: 317 val errors, about a third from just 4 val tracks (4 physical signs): one covered in stickers, one very dark, one overexposed, one washed out (original model; seen in a one-off plot that was later replaced by `results/figures/val_hardest_tracks_baseline_seed42.png`, which shows the adopted baseline's 4 hardest tracks: a color-shifted roundabout sign, a dark snow-warning sign, the same sticker-covered sign 34_00002, and a very dark priority-road sign). The train/val gap (99.2% vs 94.0%) pointed to overfitting, so the tries were standard regularizers.
  - Label smoothing trains toward 0.9 on the true class instead of 1.0, which discourages overconfident logits.
- **Rejected:**
  - AdamW weight decay 0.05 (try A): 94.15%, +0.15 points, track-level paired bootstrap CI [-0.87, +1.00], no detectable difference.
  - Try C (both): skipped, since A did not help.
  - Per-image brightness/contrast normalization: would undo the darkness corruption and confound the experiment.
  - Architecture changes: would break the explainable 291,659-parameter design.
- **Result:** try B reached **95.64%** best clean val accuracy (epoch 24), +1.65 points over the original. Paired bootstrap CI: [+1.08, +2.22] resampling images, **[+0.02, +3.39] resampling the 176 val tracks** (`results/tuning/tuning_summary.json`). Caveats: (1) picking the best of 2 tries on val makes 95.64% slightly optimistic; test stays untouched. (2) The track-level CI is 3x wider than the image-level one, because frames within a track are near-duplicates; this is the same reason test CIs will be too narrow (test images have no track ids). (3) A first attempt at A/B passed no setting due to a shell quoting bug; both reproduced the original baseline exactly (confirming determinism) and were discarded.

### 26. Test evaluation crashed once: chunk and rerun (new)
- **Stage:** 6
- **Choice:** the first test run was killed by the OS partway (after printing clean and blur 1-4 accuracies). Cause: blurring all 12,630 test images in one tensor on an 8 GB laptop. Fix: `corrupt_set` now processes 1,024 images at a time. Then the identical command was rerun.
- **Why:** memory only; the corrupted images are unchanged. Verified: the chunked version reproduces the saved val predictions exactly for blur 5, noise 3 and occlusion 4, and the rerun's clean test accuracies match the killed run's printout for all 6 models (`results/test_eval_attempt1_killed_log.txt` vs `results/test_eval_log.txt`).
- **Rejected:** treating the partial run as final (incomplete); changing anything else.
- **Result:** no model, setting or choice changed between the two runs; models were already frozen in commit `c6523f9`.

---

## Follow-up experiments (exploratory)

Run after the Stage 6 test evaluation, so test numbers below are exploratory, not pre-registered.
Every follow-up was also run on validation, and each conclusion below holds on validation alone.
CIs here resample groups of near-duplicate frames: true tracks on validation, pseudo-tracks on test
(decision 29). Sources: `results/followups/f12_{val,test}_summary.csv` (mean over seeds 42-44;
CI columns are the widest bounds across seeds), `results/followups/f12_{val,test}_comparisons.csv`
(per seed), `results/test_accuracy_followups.csv`.

### 27. F1: is BatchNorm the cause of the clean cost? (new)
- **Stage:** follow-up
- **Choice:** recompute every BatchNorm layer's running mean/variance on the clean, unaugmented training images (`src/bn_recalibrate.py`), weights unchanged (asserted). Control: the same procedure on the baseline.
- **Why:** decision 13 guessed that BN statistics averaged over clean and noisy batches caused part of the 5-7 point clean cost. If so, clean-only statistics should recover clean accuracy.
- **Rejected:** separate BN layers for clean and corrupted inputs (bigger change, more time).
- **Result:** **hypothesis rejected.** Clean accuracy did not recover: val 88.88% -> 88.59% (-0.29, widest CI [-1.40, +0.61]); test 88.21% -> 87.22% (-0.98). Robustness fell slightly (test noise mean -1.6, occlusion mean -1.5). The control behaved the same way (baseline clean -0.70 on test), and both models lost about 6-8 points on darkness, so recalibrating on unaugmented images mostly hurts; it does not fix anything. The clean cost lives in the learned weights, not in the BN statistics.

### 28. F2: gentler fix, severities 1-3 only (new)
- **Stage:** follow-up
- **Choice:** same as decision 13, but training strengths drawn from the severity 1-3 range only (noise std 0.02-0.10, occlusion area 0.05-0.15), `augment.train_max_severity: 3`. Seeds 42-44, everything else identical. Models `augmentedsev3_seed{42,43,44}`.
- **Why:** the full fix cost 5-7 clean points; training on the extreme severities may be what costs clean accuracy.
- **Rejected:** lowering p (would also cut exposure at mild severities).
- **Result:** a better trade-off. Test, mean over 3 seeds, vs baseline: clean **-2.4** points (vs -5.7 for the full fix), noise mean **+34.6** (vs +34.0), occlusion mean **+12.0** (vs +11.4); unseen darkness -3.3 (vs -6.4), blur -0.3 (vs -2.7). Directly vs the full fix: clean +3.3 (widest CI [+2.07, +4.61]), darkness +3.1, blur +2.3, noise and occlusion means within about 1 point (CIs include 0 on at least one seed). Clean macro-F1 0.867 vs 0.812 (baseline 0.906). Cost: slightly worse at the extreme severities it never trained on (noise 5: 65.9% vs 69.7%; occlusion 5: 42.0% vs 46.7%). Validation shows the same pattern (clean -2.5 vs baseline, +3.95 vs full fix), so this choice could have been made on validation before Stage 6. Figure: `results/figures/followup_f2_test_severity_seed42.png`.

### 29. F3: test CIs over pseudo-tracks (new)
- **Stage:** follow-up
- **Choice:** group test images of the same class into pseudo-tracks by average-linkage clustering on 8x8-pooled pixels, then bootstrap whole groups (`src/cluster_bootstrap.py`, `cluster_paired_bootstrap` in `src/stats.py`). The setting was chosen on **validation**, where true tracks are known, with a fixed rule: the smallest threshold whose CI widths are at least the true-track widths on all 3 headline metrics. Chosen: pool 8, threshold 2.0 (301 groups for 176 true val tracks).
- **Why:** test has no track ids, but its frames come in near-duplicate runs, so image-level CIs are too narrow (decision 25).
- **Rejected:** CNN embeddings as features (class-driven, would merge different signs of one class); a fixed number of clusters.
- **Result:** on validation, image-level CIs were 3-5x narrower than true-track CIs (clean 1.50 vs 4.39 points wide; noise mean 1.77 vs 8.41; occlusion mean 1.44 vs 5.35); clustering recovers tracks only partly (adjusted Rand index 0.47) but gives widths at or above the true-track ones (`results/followups/f3_val_calibration.csv`). On test (563 pseudo-tracks), headline CIs became **3-8x wider**, and **every headline verdict still holds on all 3 seeds**. Seed 42: clean -6.61, CI [-8.23, -5.07] (was [-7.09, -6.13]); noise mean +33.98, [+29.37, +38.35] (was [+33.40, +34.60]); occlusion mean +11.05, [+8.15, +13.79] (was [+10.62, +11.50]) (`results/followups/f3_test_pseudo_track_cis.csv`). Caveat: the rule was conservative on validation; on test the true track count is unknown, so how conservative it is there cannot be checked.
