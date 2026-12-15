"""Follow-up F3: bootstrap over pseudo-tracks instead of single images.

    python -m src.cluster_bootstrap

GTSRB test images have no track ids, but they come in runs of near-identical frames of one
physical sign, so an image-level bootstrap is too narrow. This script:
  1. Groups images of the same class by visual similarity (average-linkage clustering of
     8x8-pooled pixels, i.e. 6x6x3 = 108 features) into pseudo-tracks.
  2. On VALIDATION, where true tracks are known, reports CI widths from single images, true
     tracks, and pseudo-tracks for several clustering thresholds. The setting is chosen there
     with a fixed rule: the smallest threshold whose CI widths are at least the true-track widths
     on all 3 headline metrics (conservative). Chosen: pool 8, threshold 2.0.
  3. Applies that setting to TEST and recomputes the headline CIs for every seed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from src.data import load_config, load_split
from src.stats import cluster_paired_bootstrap, paired_bootstrap

POOL, THRESHOLD = 8, 2.0  # chosen on validation by the rule above
CANDIDATES = [(8, 1.0), (8, 1.5), (8, 2.0), (8, 2.5), (4, 3.0), (4, 4.0), (4, 5.0)]


def pseudo_tracks(images_nhwc, labels, pool, threshold):
    x = torch.from_numpy(images_nhwc).permute(0, 3, 1, 2).float() / 255.0
    feats = torch.nn.functional.avg_pool2d(x, pool).flatten(1).numpy()
    groups = np.empty(len(labels), dtype=object)
    for c in np.unique(labels):
        m = labels == c  # a track never mixes classes, so cluster within each class
        if m.sum() == 1:
            groups[m] = f"{c}_0"
            continue
        k = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                    linkage="average").fit_predict(feats[m])
        groups[m] = [f"{c}_{j}" for j in k]
    return groups


def headline_scores(npz, base, aug):
    labels, conds = npz["labels"], list(npz["conditions"])
    a = (npz[f"preds_{base}"] == labels).astype(float)
    b = (npz[f"preds_{aug}"] == labels).astype(float)
    out = {"clean": (a[0], b[0])}
    for n in ["noise", "occlusion"]:
        rows = [conds.index(f"{n}_{s}") for s in range(1, 6)]
        out[f"{n} mean sev1-5"] = (a[rows].mean(axis=0), b[rows].mean(axis=0))
    return out


def main():
    cfg = load_config("configs/default.yaml")
    results = Path(cfg["paths"]["results"])
    out_dir = results / "followups"
    out_dir.mkdir(exist_ok=True)
    n_res, seed = cfg["bootstrap"]["n_resamples"], cfg["bootstrap"]["seed"]
    d = load_split(cfg)

    # ---- validation: calibrate against true tracks
    split = pd.read_csv(results / "split.csv")
    true_tracks = split.loc[split["split"] == "val", "track_id"].to_numpy()
    val = np.load(results / "val_predictions_baseline_seed42_augmented_seed42.npz")
    scores = headline_scores(val, "baseline_seed42", "augmented_seed42")

    def widths(groups):
        row = {}
        for metric, (a, b) in scores.items():
            _, lo, hi = (paired_bootstrap(a, b, n_res, seed) if groups is None
                         else cluster_paired_bootstrap(a, b, groups, n_res, seed))
            row[f"ci_width_{metric}"] = 100 * (hi - lo)
        return row

    rows = [dict(grouping="single images", n_groups=len(true_tracks), ari=np.nan, **widths(None)),
            dict(grouping="true tracks", n_groups=len(set(true_tracks)), ari=1.0,
                 **widths(true_tracks))]
    for pool, thr in CANDIDATES:
        g = pseudo_tracks(d["val_x"], d["val_y"], pool, thr)
        rows.append(dict(grouping=f"pseudo-tracks pool {pool} threshold {thr}",
                         n_groups=len(set(g)), ari=adjusted_rand_score(true_tracks, g), **widths(g)))
    calib = pd.DataFrame(rows)
    calib.to_csv(out_dir / "f3_val_calibration.csv", index=False)
    print(calib.round(3).to_string(index=False))

    # ---- test: apply the chosen setting
    groups = pseudo_tracks(d["test_x"], d["test_y"], POOL, THRESHOLD)
    test = np.load(results / "test_predictions_all_seeds.npz")
    rows = []
    for s in [42, 43, 44]:
        for metric, (a, b) in headline_scores(test, f"baseline_seed{s}", f"augmented_seed{s}").items():
            diff, lo, hi = paired_bootstrap(a, b, n_res, seed)
            _, clo, chi = cluster_paired_bootstrap(a, b, groups, n_res, seed)
            rows.append(dict(seed=s, metric=metric, diff=100 * diff,
                             image_ci_low=100 * lo, image_ci_high=100 * hi,
                             pseudo_track_ci_low=100 * clo, pseudo_track_ci_high=100 * chi,
                             width_ratio=(chi - clo) / (hi - lo)))
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "f3_test_pseudo_track_cis.csv", index=False)
    with open(out_dir / "f3_meta.json", "w") as f:
        json.dump({"pool": POOL, "threshold": THRESHOLD,
                   "test_pseudo_tracks": int(len(set(groups))), "test_images": int(len(groups)),
                   "rule": "smallest threshold with CI widths >= true-track widths on all 3 "
                           "headline metrics, on validation"}, f, indent=2)
    print(f"test pseudo-tracks: {len(set(groups))}")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
