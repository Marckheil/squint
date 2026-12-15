"""Evaluate frozen checkpoints on clean + 20 corrupted conditions.

    python -m src.evaluate --split val --models baseline_seed42
    python -m src.evaluate --split test --models baseline_seed42 augmented_seed42 --final

Saves per-image predictions (results/<split>_predictions_<tag>.npz) and a summary CSV.
The test split refuses to run without --final (decision 16: test is used once, at Stage 6).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torchvision.transforms import v2

from src import corruptions, plots
from src.data import get_device, load_config, load_split, to_chw_tensor
from src.model import SmallCNN


def conditions():
    """[('clean', 0), ('blur', 1), ..., ('occlusion', 5)]: 21 conditions."""
    return [("clean", 0)] + [(n, s) for n in corruptions.NAMES for s in range(1, 6)]


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()  # dropout off, BatchNorm uses running stats
    return model, ckpt


@torch.no_grad()
def predict(model, images_uint8, mean, std, device, batch_size=1024):
    normalize = v2.Normalize(mean, std)
    preds = []
    for i in range(0, len(images_uint8), batch_size):
        x = normalize(images_uint8[i:i + batch_size].float() / 255.0).to(device)
        preds.append(model(x).argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--models", nargs="+", required=True, help="checkpoint names")
    parser.add_argument("--tag", default=None, help="output name suffix")
    parser.add_argument("--final", action="store_true", help="required for --split test")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("Test evaluation happens once, at Stage 6. Pass --final to confirm.")

    cfg = load_config(args.config)
    results = Path(cfg["paths"]["results"])
    figures = Path(cfg["paths"]["figures"])
    device = get_device()
    d = load_split(cfg)
    images = to_chw_tensor(d[f"{args.split}_x"])
    labels = d[f"{args.split}_y"]
    tag = args.tag or "_".join(args.models)

    models = {}
    for name in args.models:
        model, ckpt = load_model(Path(cfg["paths"]["checkpoints"]) / f"{name}.pt", device)
        # Normalization stats always come from the train split (saved in the checkpoint).
        models[name] = (model, ckpt["mean"], ckpt["std"])

    conds = conditions()
    preds = {name: np.zeros((len(conds), len(labels)), dtype=np.int16) for name in models}
    rows, examples = [], []
    for c_i, (cname, sev) in enumerate(conds):
        # One corrupted copy per condition, shared by every model (decision 21).
        x = images if cname == "clean" else corruptions.corrupt_set(
            images, cname, sev, cfg["corruptions"])
        examples.append((f"{cname} {sev}" if sev else "clean",
                         x[0].permute(1, 2, 0).numpy()))
        for name, (model, mean, std) in models.items():
            p = predict(model, x, mean, std, device)
            preds[name][c_i] = p
            rows.append({"model": name, "corruption": cname, "severity": sev,
                         "accuracy": float((p == labels).mean()),
                         "macro_f1": float(f1_score(labels, p, average="macro"))})
        print(f"{cname:9s} {sev}  " + "  ".join(
            f"{r['model']}={r['accuracy']:.4f}" for r in rows[-len(models):]), flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(results / f"{args.split}_accuracy_{tag}.csv", index=False)
    np.savez_compressed(
        results / f"{args.split}_predictions_{tag}.npz", labels=labels,
        conditions=np.array([f"{c}_{s}" for c, s in conds]),
        **{f"preds_{name}": p for name, p in preds.items()})

    plots.severity_curves(summary, figures / f"{args.split}_severity_{tag}.png",
                          f"{args.split} accuracy vs corruption severity")
    if args.split == "val":
        # One example sign shown under every condition.
        rows_fig = [("clean", [examples[0]])] + [
            (n, examples[1 + 5 * i: 6 + 5 * i]) for i, n in enumerate(corruptions.NAMES)]
        plots.corruption_examples(rows_fig, figures / "corruption_examples.png")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
