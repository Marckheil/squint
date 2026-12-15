"""Follow-ups F1 (BatchNorm recalibration) and F2 (gentler fix): comparison tables.

    python -m src.followups

Run after src.bn_recalibrate, training augmentedsev3_seed{42,43,44}, and
src.evaluate --tag followups on val and test. These are exploratory: the test set had
already been used for the main result (Stage 6).

CIs are paired and resample groups of near-duplicate frames: true tracks on validation,
pseudo-tracks on test (src/cluster_bootstrap.py, follow-up F3).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import corruptions
from src.cluster_bootstrap import POOL, THRESHOLD, pseudo_tracks
from src.data import load_config, load_split
from src.stats import cluster_paired_bootstrap

COMPARISONS = [  # (follow-up, reference, model A, model B): difference = B minus A
    ("F1 control", "baseline -> baseline_bnclean", "baseline_seed{s}", "baseline_seed{s}_bnclean"),
    ("F1", "augmented -> augmented_bnclean", "augmented_seed{s}", "augmented_seed{s}_bnclean"),
    ("F2", "baseline -> augmentedsev3", "baseline_seed{s}", "augmentedsev3_seed{s}"),
    ("F2", "augmented -> augmentedsev3", "augmented_seed{s}", "augmentedsev3_seed{s}"),
]


def metric_scores(npz, model):
    labels, conds = npz["labels"], list(npz["conditions"])
    correct = (npz[f"preds_{model}"] == labels).astype(float)
    out = {"clean": correct[0]}
    for n in corruptions.NAMES:
        rows = [conds.index(f"{n}_{s}") for s in range(1, 6)]
        out[f"{n} mean sev1-5"] = correct[rows].mean(axis=0)
    return out


def main():
    cfg = load_config("configs/default.yaml")
    results = Path(cfg["paths"]["results"])
    out_dir = results / "followups"
    n_res, seed = cfg["bootstrap"]["n_resamples"], cfg["bootstrap"]["seed"]
    d = load_split(cfg)
    split = pd.read_csv(results / "split.csv")
    groups = {"val": split.loc[split["split"] == "val", "track_id"].to_numpy(),
              "test": pseudo_tracks(d["test_x"], d["test_y"], POOL, THRESHOLD)}

    for split_name in ["val", "test"]:
        npz = np.load(results / f"{split_name}_predictions_followups.npz")
        rows = []
        for s in [42, 43, 44]:
            for follow_up, label, a_name, b_name in COMPARISONS:
                a_scores = metric_scores(npz, a_name.format(s=s))
                b_scores = metric_scores(npz, b_name.format(s=s))
                for metric in a_scores:
                    diff, lo, hi = cluster_paired_bootstrap(
                        a_scores[metric], b_scores[metric], groups[split_name], n_res, seed)
                    rows.append(dict(follow_up=follow_up, comparison=label, seed=s, metric=metric,
                                     acc_a=100 * a_scores[metric].mean(),
                                     acc_b=100 * b_scores[metric].mean(),
                                     diff=100 * diff, ci_low=100 * lo, ci_high=100 * hi))
        table = pd.DataFrame(rows)
        table.to_csv(out_dir / f"f12_{split_name}_comparisons.csv", index=False)
        summary = (table.groupby(["follow_up", "comparison", "metric"], sort=False)
                   .agg(acc_a=("acc_a", "mean"), acc_b=("acc_b", "mean"), diff_mean=("diff", "mean"),
                        diff_min=("diff", "min"), diff_max=("diff", "max"),
                        ci_low_min=("ci_low", "min"), ci_high_max=("ci_high", "max"))
                   .reset_index())
        summary.to_csv(out_dir / f"f12_{split_name}_summary.csv", index=False)
        print(f"== {split_name} (mean over 3 seeds; CI columns = widest bounds across seeds)")
        print(summary.round(2).to_string(index=False))

    from src import plots
    acc = pd.read_csv(results / "test_accuracy_followups.csv")
    trio = ["baseline_seed42", "augmented_seed42", "augmentedsev3_seed42"]
    plots.severity_curves(acc[acc["model"].isin(trio)],
                          Path(cfg["paths"]["figures"]) / "followup_f2_test_severity_seed42.png",
                          "test, seed 42: solid baseline, dashed fix (sev 1-5), dotted gentler fix (sev 1-3)",
                          models=trio)


if __name__ == "__main__":
    main()
