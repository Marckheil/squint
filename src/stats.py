"""Paired bootstrap confidence interval for an accuracy difference (decision 14)."""
import numpy as np


def paired_bootstrap(score_a, score_b, n_resamples=1000, seed=0):
    """CI for mean(score_b) - mean(score_a), resampling images.

    score_a, score_b: per-image scores for the SAME images in the same order
    (1/0 correct, or the fraction correct across severities 1-5). One set of
    resampled indices is used for both models, so the comparison stays paired.
    Returns (observed difference, 2.5th percentile, 97.5th percentile).
    """
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    assert a.shape == b.shape
    per_image_diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_resamples, len(a)))
    boot = per_image_diff[idx].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(per_image_diff.mean()), float(low), float(high)


def cluster_paired_bootstrap(score_a, score_b, groups, n_resamples=1000, seed=0):
    """Like paired_bootstrap, but resamples whole groups (e.g. tracks: frames of one sign).

    Images in one group are near-duplicates, so they are not independent evidence. Each
    resample draws groups with replacement and takes the mean per-image difference over
    all images in the drawn groups. Returns (observed difference, 2.5th, 97.5th percentile).
    """
    diff = np.asarray(score_b, dtype=float) - np.asarray(score_a, dtype=float)
    _, group_idx = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(group_idx, weights=diff)
    counts = np.bincount(group_idx).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), size=(n_resamples, len(sums)))
    boot = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def verdict(low, high):
    if low > 0:
        return "gain"
    if high < 0:
        return "loss"
    return "no detectable difference"


# ---------------------------------------------------------------- Stage 6 script

def main():
    """Paired bootstrap table: augmented minus baseline on frozen test predictions.

        python -m src.stats --baseline baseline_seed42 --augmented augmented_seed42 --pred-tag all_seeds
    """
    import argparse
    import json
    from pathlib import Path

    import pandas as pd

    from src import corruptions, plots
    from src.data import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--baseline", default="baseline_seed42")
    parser.add_argument("--augmented", default="augmented_seed42")
    parser.add_argument("--pred-tag", default=None, help="suffix of the predictions file")
    parser.add_argument("--seed-summary", nargs="+", type=int, default=None,
                        help="combine existing per-seed bootstrap tables, e.g. 42 43 44")
    args = parser.parse_args()
    if args.seed_summary:
        return seed_summary(load_config(args.config), args.split, args.seed_summary)
    cfg = load_config(args.config)
    results = Path(cfg["paths"]["results"])
    tag = f"{args.baseline}_{args.augmented}"  # outputs are named by the model pair
    pred_tag = args.pred_tag or tag
    n_res, seed = cfg["bootstrap"]["n_resamples"], cfg["bootstrap"]["seed"]
    targeted = cfg["augment"]["corruptions"]

    z = np.load(results / f"{args.split}_predictions_{pred_tag}.npz")
    labels, conds = z["labels"], list(z["conditions"])
    base = (z[f"preds_{args.baseline}"] == labels).astype(float)  # (21, N) correct/incorrect
    aug = (z[f"preds_{args.augmented}"] == labels).astype(float)

    def row(name, a, b, headline, kind):
        diff, low, high = paired_bootstrap(a, b, n_res, seed)
        return {"condition": name, "kind": kind, "headline": headline,
                "baseline_acc": float(a.mean()), "augmented_acc": float(b.mean()),
                "diff": diff, "ci_low": low, "ci_high": high,
                "verdict": verdict(low, high) if headline else
                f"exploratory: {verdict(low, high)}"}

    rows = [row("clean", base[0], aug[0], True, "clean")]
    for n in corruptions.NAMES:
        idx = [conds.index(f"{n}_{s}") for s in range(1, 6)]
        # Decision 23: per-image mean over the 5 severities, then resample images.
        rows.append(row(f"{n} mean sev1-5", base[idx].mean(axis=0), aug[idx].mean(axis=0),
                        n in targeted, "targeted" if n in targeted else "unseen"))
    for n in corruptions.NAMES:
        for s in range(1, 6):
            i = conds.index(f"{n}_{s}")
            rows.append(row(f"{n} {s}", base[i], aug[i], False,
                            "targeted" if n in targeted else "unseen"))
    table = pd.DataFrame(rows)
    table.to_csv(results / f"{args.split}_bootstrap_{tag}.csv", index=False)

    shown = pd.concat([table[table["headline"]],
                       table[~table["headline"] & table["condition"].str.contains("mean")]])
    plots.before_after(shown.reset_index(drop=True),
                       Path(cfg["paths"]["figures"]) / f"{args.split}_before_after_{tag}.png", args.split)
    plots.before_after(table.reset_index(drop=True),
                       Path(cfg["paths"]["figures"]) / f"{args.split}_before_after_all_{tag}.png", args.split)
    with open(results / f"{args.split}_bootstrap_{tag}_meta.json", "w") as f:
        json.dump({"n_images": int(len(labels)), "n_resamples": n_res, "seed": seed,
                   "targeted_corruptions": targeted,
                   "headline_metrics": table.loc[table["headline"], "condition"].tolist()},
                  f, indent=2)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))


def seed_summary(cfg, split, seeds):
    """Mean, min and max of the difference across seeds, next to the mean CI half-width."""
    from pathlib import Path

    import pandas as pd
    results = Path(cfg["paths"]["results"])
    tables = [pd.read_csv(results / f"{split}_bootstrap_baseline_seed{s}_augmented_seed{s}.csv")
              for s in seeds]
    allt = pd.concat(tables)
    allt["ci_halfwidth"] = (allt["ci_high"] - allt["ci_low"]) / 2
    g = allt.groupby("condition", sort=False)
    out = pd.DataFrame({
        "baseline_mean": g["baseline_acc"].mean(), "augmented_mean": g["augmented_acc"].mean(),
        "diff_mean": g["diff"].mean(), "diff_min": g["diff"].min(), "diff_max": g["diff"].max(),
        "ci_halfwidth_mean": g["ci_halfwidth"].mean(),
        "verdict_all_seeds": g["verdict"].agg(
            lambda v: v.iloc[0] if v.nunique() == 1 else "mixed: " + "/".join(v)),
    }).reset_index()
    out.to_csv(results / f"{split}_seed_summary.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
