"""Stage 4: diagnose the baseline on VALIDATION only.

    python -m src.diagnose --tag baseline_seed42

Reads results/val_predictions_<tag>.npz (from src.evaluate) and writes:
  results/val_drops_<tag>.csv           mean accuracy drop per corruption (decision 12)
  results/val_per_class_<tag>.csv       per-class recall, clean and worst condition
  results/figures/confusion_*.png       clean vs worst condition
  results/figures/misclassified_*.png   grid of wrong predictions
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src import corruptions, plots
from src.data import load_config, load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--tag", default="baseline_seed42")
    parser.add_argument("--model", default="baseline_seed42")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results = Path(cfg["paths"]["results"])
    figures = Path(cfg["paths"]["figures"])

    npz = np.load(results / f"val_predictions_{args.tag}.npz")
    labels, conds = npz["labels"], list(npz["conditions"])
    preds = npz[f"preds_{args.model}"]
    correct = preds == labels  # (21, N)
    acc = dict(zip(conds, correct.mean(axis=1)))
    clean_acc = acc["clean_0"]

    # Decision 12: mean drop over severities 1-5, on validation.
    drops = pd.DataFrame([{
        "corruption": n,
        "mean_accuracy_sev1to5": float(np.mean([acc[f"{n}_{s}"] for s in range(1, 6)])),
        "mean_drop_points": float(100 * (clean_acc - np.mean([acc[f"{n}_{s}"] for s in range(1, 6)]))),
        "sev5_accuracy": float(acc[f"{n}_5"]),
    } for n in corruptions.NAMES]).sort_values("mean_drop_points", ascending=False)
    drops.to_csv(results / f"val_drops_{args.tag}.csv", index=False)
    chosen = drops["corruption"].head(2).tolist()

    worst_cond = min((c for c in conds if c != "clean_0"), key=lambda c: acc[c])
    w = conds.index(worst_cond)
    classes = np.arange(43)

    def recall(row):
        return [float(correct[row][labels == c].mean()) for c in classes]

    per_class = pd.DataFrame({"class": classes,
                              "n_val": [int((labels == c).sum()) for c in classes],
                              "recall_clean": recall(0),
                              f"recall_{worst_cond}": recall(w)})
    for n in corruptions.NAMES:  # mean over severities, per class
        rows = [conds.index(f"{n}_{s}") for s in range(1, 6)]
        per_class[f"recall_{n}_mean"] = [float(correct[rows][:, labels == c].mean())
                                         for c in classes]
    per_class.to_csv(results / f"val_per_class_{args.tag}.csv", index=False)

    for row, name in [(0, "clean_0"), (w, worst_cond)]:
        cm = confusion_matrix(labels, preds[row], labels=classes)
        plots.confusion(cm, figures / f"confusion_{args.model}_{name}.png",
                        f"{args.model}, val, {name} (acc {acc[name]:.3f})")

    # Most frequent confusions (true -> predicted) on clean and worst condition.
    def top_confusions(row, k=10):
        wrong = preds[row] != labels
        pairs = pd.Series(list(zip(labels[wrong], preds[row][wrong]))).value_counts().head(k)
        return [{"true": int(t), "pred": int(p), "count": int(c)} for (t, p), c in pairs.items()]

    # Grid of misclassified images under each chosen corruption at severity 3, plus clean.
    d = load_split(cfg)
    images = d["val_x"]
    import torch
    from src.data import to_chw_tensor
    grid_imgs, grid_titles = [], []
    rng = np.random.default_rng(0)
    for cname in ["clean_0"] + [f"{n}_3" for n in chosen]:
        row = conds.index(cname)
        wrong = np.flatnonzero(preds[row] != labels)
        pick = rng.choice(wrong, size=min(8, len(wrong)), replace=False)
        if cname == "clean_0":
            shown = images[pick]
        else:
            n, s = cname.rsplit("_", 1)
            shown = corruptions.corrupt_set(to_chw_tensor(images), n, int(s), cfg["corruptions"])[
                torch.as_tensor(pick)].permute(0, 2, 3, 1).numpy()
        for i, img in zip(pick, shown):
            grid_imgs.append(img)
            grid_titles.append(f"{cname}\ntrue {labels[i]} pred {preds[row][i]}")
    plots.image_grid(grid_imgs, grid_titles, figures / f"misclassified_{args.model}.png")

    report = {
        "clean_val_accuracy": float(clean_acc),
        "drops": drops.to_dict(orient="records"),
        "chosen_corruptions": chosen,
        "worst_condition": worst_cond,
        "worst_condition_accuracy": float(acc[worst_cond]),
        "worst_10_classes_clean": per_class.nsmallest(10, "recall_clean")[
            ["class", "n_val", "recall_clean"]].to_dict(orient="records"),
        "worst_10_classes_worst_condition": per_class.nsmallest(10, f"recall_{worst_cond}")[
            ["class", "n_val", f"recall_{worst_cond}"]].to_dict(orient="records"),
        "top_confusions_clean": top_confusions(0),
        "top_confusions_worst": top_confusions(w),
    }
    # Failure pattern: collapse onto one class. Most-predicted class per condition.
    lines = ["condition: most-predicted class, share of all predictions (true share of that class in val)"]
    for i, c in enumerate(conds):
        v, cnt = np.unique(preds[i], return_counts=True)
        k = cnt.argmax()
        lines.append(f"{c:12s} class {v[k]:2d}  {cnt[k] / len(labels):.3f}  (true {np.mean(labels == v[k]):.3f})")
    (results / f"val_prediction_collapse_{args.tag}.txt").write_text("\n".join(lines) + "\n")

    # Failure pattern: accuracy by image brightness quartile (Q1 darkest).
    bright = images.reshape(len(labels), -1).mean(axis=1) / 255
    bins = np.digitize(bright, np.quantile(bright, [0.25, 0.5, 0.75]))
    lines = ["val accuracy by image-brightness quartile (Q1 darkest)",
             "condition   " + "  ".join(f"Q{i + 1}({bright[bins == i].mean():.2f})" for i in range(4))]
    for c in ["clean_0", "noise_2", "noise_3", "occlusion_3", "blur_3", "darkness_3"]:
        ok = correct[conds.index(c)]
        lines.append(f"{c:11s} " + "  ".join(f"{ok[bins == b].mean():.3f}     " for b in range(4)))
    (results / f"val_noise_by_brightness_{args.tag}.txt").write_text("\n".join(lines) + "\n")

    # The val tracks (physical signs) with the most clean errors, next to other tracks of the class.
    split = pd.read_csv(results / "split.csv")
    meta_val = split[split["split"] == "val"].reset_index(drop=True)
    meta_train = split[split["split"] == "train"].reset_index(drop=True)
    wrong_tracks = meta_val.loc[~correct[0], "track_id"].value_counts().head(4)
    imgs, titles = [], []
    for track, n_wrong in wrong_tracks.items():
        idx = np.flatnonzero(meta_val["track_id"] == track)
        for i in idx[[0, 10, 20, 29]]:
            imgs.append(images[i]); titles.append(f"val {track}\n{n_wrong}/30 wrong")
        cls = int(meta_val.loc[idx[0], "label"])
        others = np.flatnonzero(meta_train["label"] == cls)
        for i in others[np.linspace(0, len(others) - 1, 4).astype(int)]:
            imgs.append(d["train_x"][i]); titles.append(f"train, class {cls}\n{meta_train.loc[i, 'track_id']}")
    plots.image_grid(imgs, titles, figures / f"val_hardest_tracks_{args.model}.png", per_row=8)

    with open(results / f"val_diagnosis_{args.tag}.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
