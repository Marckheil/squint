"""Shared core of the interactive demo (app.py) and its README GIF (src/make_gif.py).

Both call render(), so the GIF frames are exactly what the app shows.

    python -m src.demo --build-samples    # one-time: save a fixed random sample of test images

Honesty rules:
  - Images are a fixed random sample of the test set (seed 0), not hand-picked.
  - Corrupted images are generated with the same per-image seeds as the test evaluation,
    so each one is byte-identical to the image the models were scored on.
  - The accuracy printed under each model is its measured test accuracy for that condition
    over all 12,630 test images (seed 42), read from results/, not computed from the sample.
"""
import argparse
import io
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import v2

from src import corruptions
from src.model import SmallCNN

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "demo" / "samples.npz"
N_SAMPLES = 60
MODELS = [  # (checkpoint, panel title)
    ("baseline_seed42", "Baseline"),
    ("augmented_seed42", "Fix: noise + occlusion, sev 1-5"),
    ("augmentedsev3_seed42", "Gentler fix: sev 1-3"),
]

CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70",
    "Speed limit 80", "End of speed limit 80", "Speed limit 100", "Speed limit 120", "No passing",
    "No passing for trucks", "Right-of-way at junction", "Priority road", "Yield", "Stop",
    "No vehicles", "Trucks prohibited", "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road", "Road narrows on right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout", "End of no passing", "End no passing (trucks)",
]


def build_samples():
    """Save N_SAMPLES random test images (seed 0) with their test-set indices and labels."""
    from src.data import load_config, load_split
    cfg = load_config(ROOT / "configs" / "default.yaml")
    d = load_split(cfg)
    idx = np.sort(np.random.default_rng(0).choice(len(d["test_y"]), N_SAMPLES, replace=False))
    SAMPLES.parent.mkdir(exist_ok=True)
    np.savez_compressed(SAMPLES, images=d["test_x"][idx], labels=d["test_y"][idx], test_index=idx)
    print(f"saved {N_SAMPLES} samples to {SAMPLES}")


@lru_cache(maxsize=1)
def load_assets():
    s = np.load(SAMPLES)
    models = []
    for name, title in MODELS:
        ckpt = torch.load(ROOT / "results" / "checkpoints" / f"{name}.pt", map_location="cpu")
        model = SmallCNN()
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        models.append((name, title, model, v2.Normalize(ckpt["mean"], ckpt["std"])))
    acc = pd.read_csv(ROOT / "results" / "test_accuracy_followups.csv")
    return s["images"], s["labels"], s["test_index"], models, acc


def corrupted_image(image_hwc, test_index, corruption, severity):
    """The exact image the test evaluation used for (corruption, severity, test_index)."""
    x = torch.from_numpy(image_hwc).permute(2, 0, 1).float() / 255.0
    if severity > 0:
        value = corruptions_table()[corruption][severity - 1]
        g = torch.Generator().manual_seed(corruptions.image_seed(corruption, severity, int(test_index)))
        x = corruptions.round_to_8bit(corruptions.apply(x, corruption, value, generator=g))
    return x  # (3, 48, 48) in [0, 1]


@lru_cache(maxsize=1)
def corruptions_table():
    import yaml
    with open(ROOT / "configs" / "default.yaml") as f:
        return yaml.safe_load(f)["corruptions"]


@torch.no_grad()
def predict(sample, corruption, severity):
    images, labels, test_index, models, acc = load_assets()
    x = corrupted_image(images[sample], test_index[sample], corruption, severity)
    out = []
    for name, title, model, normalize in models:
        probs = torch.softmax(model(normalize(x).unsqueeze(0)), dim=1)[0].numpy()
        cond = acc[(acc["model"] == name) & (acc["corruption"] == ("clean" if severity == 0 else corruption))
                   & (acc["severity"] == severity)]
        out.append((title, probs, float(cond["accuracy"].iloc[0])))
    return x, int(labels[sample]), out


def render(sample, corruption, severity):
    """One frame: the (corrupted) sign plus each model's top-5 predictions. Returns a PIL image."""
    x, label, results = predict(sample, corruption, severity)
    condition = "clean" if severity == 0 else f"{corruption}, severity {severity}"
    fig = plt.figure(figsize=(13, 4.2))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1.15, 1.15, 1.15], wspace=0.75)
    ax = fig.add_subplot(grid[0])
    ax.imshow(x.permute(1, 2, 0).numpy(), interpolation="nearest")
    ax.set_title(f"True: {CLASS_NAMES[label]}", fontsize=10)
    ax.set_xlabel(f"test image #{sample + 1} of {N_SAMPLES} (random sample)\n{condition}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for i, (title, probs, test_acc) in enumerate(results):
        ax = fig.add_subplot(grid[i + 1])
        top = np.argsort(probs)[::-1][:5]
        pred = top[0]
        colors = ["tab:green" if c == label else ("tab:red" if c == pred else "lightgray") for c in top]
        ax.barh(range(5), probs[top] * 100, color=colors)
        ax.set_yticks(range(5))
        ax.set_yticklabels([CLASS_NAMES[c] for c in top], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("confidence (%)", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        verdict = "correct" if pred == label else "WRONG"
        ax.set_title(f"{title}\n{verdict}", fontsize=9.5,
                     color="tab:green" if pred == label else "tab:red")
        ax.text(0.5, -0.24, f"test accuracy, this condition:\n{100 * test_acc:.1f}% of 12,630 images",
                transform=ax.transAxes, ha="center", va="top", fontsize=8, color="dimgray")
    fig.subplots_adjust(left=0.03, right=0.99, top=0.84, bottom=0.24)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-samples", action="store_true")
    if parser.parse_args().build_samples:
        build_samples()
