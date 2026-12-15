# Squint

**A traffic-sign classifier that scores 94.5% on clean test images falls to 16.6% under sensor noise.
Targeted augmentation recovers most of that, and paired bootstrap confidence intervals show both the
gain and its price.**

A small CNN, trained from scratch in PyTorch on GTSRB (German traffic signs, 43 classes), is tested
under 4 synthetic corruptions at 5 severities. I measure the drop, diagnose it on validation, fix the
2 worst corruptions with targeted augmentation, then evaluate both frozen models once on the test set,
with paired bootstrap 95% CIs and 3 training seeds.

The point: a headline accuracy number is not the whole truth, and an improvement is not real until
it is tested against noise.

## Demo

**Try it in the browser: [huggingface.co/spaces/Marckheil/squint](https://huggingface.co/spaces/Marckheil/squint)**
(every view pre-rendered by the same code as the local app, so the output is identical).

![Demo: three models under increasing noise and occlusion](results/figures/demo.gif)

Each frame comes from the interactive app (`python app.py`). It renders the same images, the same way,
as you see when you drag its severity slider. Sign images are a fixed random sample of 60 test images
(the GIF shows images #6, #1 and #2, chosen by rule, not by outcome). Each corrupted image is
byte-identical to the one the models were scored on. The grey line under each model is its measured
accuracy for that condition over all 12,630 test images.

```bash
pip install -r requirements-demo.txt
python app.py      # open http://127.0.0.1:7860
```

## Results (test set, 12,630 images)

Headline metrics were fixed before the test set was touched: clean accuracy, and mean accuracy over
severities 1-5 for the 2 targeted corruptions. Difference = augmented minus baseline, with paired
bootstrap 95% CI (1,000 resamples), seed 42. The last column shows the same difference for all 3 seeds.

| Metric | Baseline | Augmented | Difference (points) | 95% CI | Verdict | Seeds 42 / 43 / 44 |
|---|---|---|---|---|---|---|
| Clean accuracy | 94.50% | 87.89% | **-6.61** | [-7.09, -6.13] | loss | -6.6 / -5.0 / -5.5 |
| Noise, mean sev 1-5 (targeted) | 45.62% | 79.60% | **+33.98** | [+33.40, +34.60] | gain | +34.0 / +32.4 / +35.7 |
| Occlusion, mean sev 1-5 (targeted) | 58.16% | 69.21% | **+11.05** | [+10.62, +11.50] | gain | +11.1 / +12.0 / +11.1 |
| Darkness, mean sev 1-5 (not trained on) | 69.15% | 62.82% | -6.32 | [-6.58, -6.05] | exploratory | -6.3 / -5.6 / -7.5 |
| Blur, mean sev 1-5 (not trained on) | 76.22% | 72.67% | -3.55 | [-3.89, -3.19] | exploratory | -3.6 / -3.0 / -1.5 |

At the hardest level, noise severity 5 goes from 16.58% to 69.14% and occlusion severity 5 from
18.75% to 47.26% (seed 42).

**What this says:**
- The fix works where it was aimed: large, consistent gains on noise and occlusion, on every seed.
- It is not free. Clean accuracy drops by about 5-7 points, and the drop is larger for rare classes
  (clean macro-F1 0.922 -> 0.809).
- It does not transfer. The model got *worse* on darkness and blur, which it never trained on.
  Robustness to one shift does not buy robustness to another.

Sources: [results/test_bootstrap_baseline_seed42_augmented_seed42.csv](results/test_bootstrap_baseline_seed42_augmented_seed42.csv),
[results/test_seed_summary.csv](results/test_seed_summary.csv), [results/test_accuracy_all_seeds.csv](results/test_accuracy_all_seeds.csv).

![Effect of augmentation with 95% CIs](results/figures/test_before_after_baseline_seed42_augmented_seed42.png)

![Test accuracy vs severity](results/figures/test_severity_seed42.png)

## What broke, and why (validation diagnosis)

Full write-up: [results/diagnosis.md](results/diagnosis.md). All choices were made on validation.

1. **Noise hits dark images hardest.** On clean images the darkest quarter of images scores as well as
   the rest (95.8%). Under mild noise (std 0.05) the darkest quarter falls to 28.9% while the brightest
   keeps 81.1%. Fixed-size noise drowns the small pixel differences of dim images.
2. **Under heavy corruption the model collapses onto one class.** At occlusion severity 5, 54% of all
   predictions become class 15, "no vehicles": a red ring with an empty white center, which is exactly
   what a sign looks like when a gray square covers its symbol.
3. **Clean errors are look-alikes on a few hard physical signs** (a sign covered in stickers, very dark
   or color-shifted signs), which matter because each rare class has only 1-2 validation tracks.

![One sign under every corruption](results/figures/corruption_examples.png)

## Follow-up experiments (exploratory)

Run after the test set had been used, so these numbers are exploratory; each conclusion also holds on
validation alone. Details: [docs/DECISIONS.md](docs/DECISIONS.md), decisions 27-29.

**F1. Is BatchNorm the cause of the clean cost? No.** Recomputing the augmented model's BatchNorm
statistics on clean images (weights unchanged) did not recover clean accuracy (test 88.2% -> 87.2%,
mean of 3 seeds), so the cost is in the learned weights.

**F2. A gentler fix is a better trade-off.** Training on severities 1-3 only, instead of 1-5:

| Test, mean of 3 seeds, vs baseline | Full fix (sev 1-5) | Gentler fix (sev 1-3) |
|---|---|---|
| Clean | -5.7 | **-2.4** |
| Noise, mean sev 1-5 | +34.0 | +34.6 |
| Occlusion, mean sev 1-5 | +11.4 | +12.0 |
| Darkness (unseen) | -6.4 | -3.3 |
| Blur (unseen) | -2.7 | -0.3 |

Same average robustness at less than half the clean cost. The price: slightly lower accuracy at the
extreme severities it never trained on (noise 5: 65.9% vs 69.7%). Validation shows the same pattern,
so this is the fix I would choose next time.

![Gentler fix vs full fix](results/figures/followup_f2_test_severity_seed42.png)

**F3. Honest confidence intervals.** Test images have no track ids, so I grouped near-identical frames
into pseudo-tracks by clustering pixels, with the setting calibrated on validation (where true tracks
are known) to give intervals at least as wide as true tracks. Resampling pseudo-tracks makes the
headline CIs 3-8x wider: for seed 42, noise +33.98 goes from [+33.40, +34.60] to [+29.37, +38.35] and
clean -6.61 from [-7.09, -6.13] to [-8.23, -5.07]. Every headline verdict still holds on all 3 seeds.

## Design decisions

Every decision, its alternatives, and its measured result: [docs/DECISIONS.md](docs/DECISIONS.md) (29 entries).

- **Split by track, not by image.** Each GTSRB track is 30 frames of the same physical sign. A random
  image split would put near-duplicates in train and val and inflate val accuracy. 712 train / 176 val
  tracks, 0 overlap (asserted and tested).
- **Small custom CNN** (3 conv blocks, 291,659 parameters), so every layer can be explained. Adam,
  25 epochs with cosine decay, best checkpoint by clean val accuracy, cross-entropy with label smoothing
  0.1. Label smoothing was adopted after the first baseline missed a 95% val target; that tuning step,
  including the try that did not help, is logged in decision 25.
- **Corruptions applied after resizing to 48x48, rounded to 8-bit, before normalization**, so a
  severity means the same thing for every image. Evaluation corruptions are seeded per image, so every
  model sees byte-identical inputs.
- **Targeted augmentation:** the 2 corruptions with the largest validation drop (noise, occlusion).
  With p=0.5, one of them is applied at a strength drawn from the continuous severity 1-5 range.
  Darkness and blur were left out on purpose, to test transfer.
- **Paired bootstrap:** both models are scored on the same images, so I resample images once and compute
  the difference on each resample, instead of checking whether two separate intervals overlap. For
  "mean over severities", each image's 5 results are averaged first, so the image stays the unit.
- **Test set used once,** after all 6 models were frozen and committed (commit `a22d193`).

## Limitations

- **Synthetic corruptions are not real weather.** Gaussian noise, a gray square and a pixel multiplier
  are stand-ins for sensor noise, occlusion and night; real conditions combine effects (glare, motion,
  rain).
- **Trained and tested on the same corruption types.** The gains are on the corruptions the model
  trained on; the 2 unseen ones got worse.
- **The headline CIs are too narrow.** Test images come in runs of frames from the same physical sign,
  and the image-level bootstrap treats them as independent. On validation, true-track CIs were 3-5x
  wider than image-level ones; on test, pseudo-track CIs are 3-8x wider (follow-up F3). Seeds tell the
  same story: the clean difference moves 1.6 points across seeds. The verdicts survive all of this.
  Pseudo-tracks only approximate the true tracks (adjusted Rand index 0.47 on validation).
- **One dataset, one small model, 3 seeds.** A larger model might pay a smaller clean cost.
- **Selection on validation.** The label-smoothing tuning and the choice of corruptions used validation,
  so validation numbers are slightly optimistic; test numbers are not affected.
- Resizing non-square crops to 48x48 slightly distorts some signs.

## How to run

Python 3.12, about 1 GB of disk for the data. Every stage was run on an Apple M2 laptop (mps); the
code picks cuda, then mps, then cpu.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Stage 1: download GTSRB, cache 48x48 images, split by track, normalization stats
python -m src.data

# Stage 2: baseline (about 4-5 min per run on an M2)
python -m src.train --mode baseline --seed 42

# Stages 3-4: corruption sweep and diagnosis, validation only
python -m src.evaluate --split val --models baseline_seed42
python -m src.diagnose --tag baseline_seed42 --model baseline_seed42

# Stage 5: augmented model (targeted corruptions are set in configs/default.yaml)
python -m src.train --mode augmented --seed 42
python -m src.evaluate --split val --models baseline_seed42 augmented_seed42 --tag baseline_seed42_augmented_seed42

# Optional: extra seeds
for s in 43 44; do python -m src.train --mode baseline --seed $s; python -m src.train --mode augmented --seed $s; done

# Stage 6: test set, once (refuses to run without --final)
python -m src.evaluate --split test --final --tag all_seeds --models \
  baseline_seed42 augmented_seed42 baseline_seed43 augmented_seed43 baseline_seed44 augmented_seed44
for s in 42 43 44; do python -m src.stats --split test --baseline baseline_seed$s --augmented augmented_seed$s --pred-tag all_seeds; done
python -m src.stats --split test --seed-summary 42 43 44

# Follow-ups (exploratory): BatchNorm recalibration, gentler fix, pseudo-track CIs
python -m src.bn_recalibrate --models baseline_seed42 augmented_seed42 baseline_seed43 augmented_seed43 baseline_seed44 augmented_seed44
for s in 42 43 44; do python -m src.train --mode augmented --seed $s --run-name augmentedsev3_seed$s --set augment.train_max_severity=3; done
python -m src.evaluate --split val --tag followups --models $(for s in 42 43 44; do echo baseline_seed$s augmented_seed$s augmentedsev3_seed$s baseline_seed${s}_bnclean augmented_seed${s}_bnclean; done)
python -m src.evaluate --split test --final --tag followups --models $(for s in 42 43 44; do echo baseline_seed$s augmented_seed$s augmentedsev3_seed$s baseline_seed${s}_bnclean augmented_seed${s}_bnclean; done)
python -m src.cluster_bootstrap
python -m src.followups

# Sanity tests: no track overlap, parameter count, corruption range and determinism, bootstrap self-check
python -m pytest tests -q
```

The trained checkpoints are committed in `results/checkpoints/` (about 1.2 MB each), so the evaluation
and statistics steps can be checked without retraining.

## Layout

```
configs/default.yaml   every hyperparameter, seed, path and severity value
src/data.py            download, cache, track split, transforms
src/model.py           SmallCNN
src/train.py           training loop (--mode baseline|augmented, --seed)
src/corruptions.py     blur, darkness, noise, occlusion
src/evaluate.py        clean + 20 corrupted conditions, per-image predictions
src/diagnose.py        validation diagnosis
src/stats.py           paired bootstrap (image- and group-level) and seed summary
src/bn_recalibrate.py  follow-up F1
src/cluster_bootstrap.py  follow-up F3: pseudo-tracks
src/followups.py       follow-up F1/F2 comparison tables
src/demo.py            demo core: sample images, predictions, render() for app and GIF
src/make_gif.py        README GIF from render()
app.py                 interactive demo (Gradio)
src/build_space.py     pre-renders every demo view into a free static Hugging Face Space
demo/samples.npz       fixed random sample of 60 test images
src/plots.py           figures
tests/test_sanity.py   sanity tests
docs/DECISIONS.md      decision log with measured results
results/               metrics, predictions, figures, checkpoints
```
