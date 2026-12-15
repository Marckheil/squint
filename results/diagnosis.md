# Stage 4 diagnosis (validation only)

Model: `baseline_seed42` (label smoothing 0.1, decision 25), clean val accuracy **95.64%**.
Sources: `val_accuracy_baseline_seed42.csv`, `val_drops_baseline_seed42.csv`,
`val_diagnosis_baseline_seed42.json`, `val_per_class_baseline_seed42.csv`,
`val_prediction_collapse_baseline_seed42.txt`, `val_noise_by_brightness_baseline_seed42.txt`.
Test set not used.

## The 2 corruptions to fix (decision 12)

Mean accuracy drop over severities 1-5, relative to clean val (95.64%):

| Corruption | Mean acc, sev 1-5 | Mean drop (points) | Sev 5 acc |
|---|---|---|---|
| **noise** | 47.5% | **48.1** | 16.7% |
| **occlusion** | 59.8% | **35.8** | 18.9% |
| darkness | 73.6% | 22.1 | 31.4% |
| blur | 78.2% | 17.5 | 45.6% |

**Chosen: noise and occlusion.** Darkness and blur stay out of training and serve as the
"unseen corruption" check in Stage 6.

## Top 3 failure patterns

**1. Noise hits dark images hardest.** Clean accuracy is flat across brightness quartiles
(95.8% darkest vs 93.5% brightest). Under noise severity 2 (std 0.05), the darkest quartile
falls to **28.9%** while the brightest keeps **81.1%**; at severity 3, 6.9% vs 65.0%.
Noise has a fixed size, so it swamps the small pixel differences in dim images
(low signal-to-noise). GTSRB is dark on average (train mean about 0.32), so this matters.
Darkness shows the same gradient, much weaker (72.7% vs 91.5% at severity 3).

**2. Under heavy corruption the model collapses onto one "default" class.**
The single most-predicted class takes a growing share of all predictions:
- occlusion 5: **class 15 gets 54.1%** of predictions (true share 1.7%). Class 15 ("no vehicles")
  is a red ring with an empty white interior. A gray square over the symbol makes almost any round
  sign look like an empty ring.
- darkness 5: class 19 gets 44.1% (true share 0.6%).
- noise 3-5: class 7 gets 24-32% (true share 3.4%).
So the errors are not random: once the symbol is unreadable, the model falls back on the
class whose look survives the corruption best.

**3. Clean errors are fine-grained look-alikes in a few hard tracks.**
Top clean confusions: 11 <-> 30 (20 each way; both red triangles with a small dark symbol),
42 -> 41 (18; both "end of" signs with a diagonal bar), 19 -> 23 (17), 34 -> 35 (17; mirrored arrows).
Lowest clean recall: classes 19 and 42 (0.40), 40 (0.53), 34 (0.57), 29 (0.60). Each has only
1-2 val tracks, so one hard physical sign sets the class score (see `figures/val_hardest_tracks_baseline_seed42.png`:
stickers, darkness, color cast). These are not what augmentation targets.

## Figures
- `figures/val_severity_baseline_seed42.png`: accuracy vs severity.
- `figures/corruption_examples.png`: one sign under all 20 conditions.
- `figures/confusion_baseline_seed42_clean_0.png`, `figures/confusion_baseline_seed42_noise_5.png`.
- `figures/misclassified_baseline_seed42.png`: wrong predictions, clean / noise 3 / occlusion 3.

## What this predicts for Stage 5 (expectation, not a result)
Training on noise should help most on dark images. Training with gray squares should
reduce the collapse onto class 15. A possible cost: some clean accuracy.
