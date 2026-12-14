"""Data: download GTSRB, cache resized images, split train/val by track, build loaders.

Run as a script for Stage 1:
    python -m src.data --config configs/default.yaml
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import v2

from src import corruptions

TRAIN_FILE_PATTERN = re.compile(r"^(\d{5})_(\d{5})\.ppm$")  # <track>_<frame>.ppm


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_device():
    """Decision 17: cuda, then mps, then cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- download + cache

def download(data_root):
    """Let torchvision fetch both splits (decision 1). Returns the two datasets."""
    train = datasets.GTSRB(data_root, split="train", download=True)
    test = datasets.GTSRB(data_root, split="test", download=True)
    return train, test


def list_train_files(data_root):
    """List training images and parse class / track / frame from the path.

    Expected: .../Training/00000/00003_00017.ppm -> class 0, track 3, frame 17.
    Raises if any file breaks the pattern (spec Stage 1: stop if it does not hold).
    """
    train_dir = Path(data_root) / "gtsrb" / "GTSRB" / "Training"
    rows = []
    for path in sorted(train_dir.glob("*/*.ppm")):
        match = TRAIN_FILE_PATTERN.match(path.name)
        if match is None or not path.parent.name.isdigit():
            raise ValueError(f"Unexpected training file name: {path}")
        class_id = int(path.parent.name)
        track = int(match.group(1))
        rows.append({
            "path": str(path.relative_to(data_root)),
            "label": class_id,
            "track": track,
            "frame": int(match.group(2)),
            # Track numbers restart in every class folder, so the unique id needs both.
            "track_id": f"{class_id:02d}_{track:05d}",
        })
    return pd.DataFrame(rows)


def resize_to_uint8(img, size):
    """PIL image -> (size, size, 3) uint8 array. Non-square images get squashed."""
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def build_cache(cfg):
    """Resize every image to 48x48 once and save it (decision 20)."""
    data_root = Path(cfg["paths"]["data_root"])
    cache = Path(cfg["paths"]["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    size = cfg["data"]["image_size"]
    train_ds, test_ds = download(data_root)

    meta = list_train_files(data_root)
    # Our own file listing must agree with torchvision's dataset.
    assert len(meta) == len(train_ds), (len(meta), len(train_ds))
    train_images = np.stack([
        resize_to_uint8(Image.open(data_root / p), size) for p in meta["path"]
    ])
    np.save(cache / "train_images.npy", train_images)
    meta.to_csv(cache / "train_meta.csv", index=False)

    test_images, test_labels = [], []
    for img, label in test_ds:  # public API: (PIL image, label)
        test_images.append(resize_to_uint8(img, size))
        test_labels.append(label)
    np.save(cache / "test_images.npy", np.stack(test_images))
    np.save(cache / "test_labels.npy", np.array(test_labels, dtype=np.int64))


def load_cache(cfg):
    cache = Path(cfg["paths"]["cache"])
    return {
        "train_images": np.load(cache / "train_images.npy"),
        "train_meta": pd.read_csv(cache / "train_meta.csv"),
        "test_images": np.load(cache / "test_images.npy"),
        "test_labels": np.load(cache / "test_labels.npy"),
    }


# ---------------------------------------------------------------- split

def split_by_track(meta, val_fraction, seed):
    """Decision 2: pick ~val_fraction of each class's tracks for validation.

    Every frame of a track goes to the same side, so the same physical sign
    never appears in both train and val. Returns a boolean array: True = val.
    """
    rng = np.random.default_rng(seed)
    val_tracks = set()
    for class_id in sorted(meta["label"].unique()):
        tracks = sorted(meta.loc[meta["label"] == class_id, "track_id"].unique())
        assert len(tracks) >= 2, f"class {class_id} has {len(tracks)} track(s)"
        n_val = max(1, round(val_fraction * len(tracks)))
        n_val = min(n_val, len(tracks) - 1)  # keep at least one train track
        val_tracks.update(rng.choice(tracks, size=n_val, replace=False))
    return meta["track_id"].isin(val_tracks).to_numpy()


def check_no_track_overlap(meta, is_val):
    train_tracks = set(meta.loc[~is_val, "track_id"])
    val_tracks = set(meta.loc[is_val, "track_id"])
    overlap = train_tracks & val_tracks
    assert not overlap, f"{len(overlap)} tracks in both train and val"


def channel_stats(images_uint8):
    """Decision 4: per-channel mean/std on [0,1] pixels of the given (train) images."""
    x = images_uint8.astype(np.float64) / 255.0
    return x.mean(axis=(0, 1, 2)).tolist(), x.std(axis=(0, 1, 2)).tolist()


def load_split(cfg):
    """Load cached arrays plus the saved split and normalization stats."""
    data = load_cache(cfg)
    results = Path(cfg["paths"]["results"])
    split = pd.read_csv(results / "split.csv")
    is_val = (split["split"] == "val").to_numpy()
    with open(results / "norm_stats.json") as f:
        norm = json.load(f)
    labels = data["train_meta"]["label"].to_numpy()
    return {
        "train_x": data["train_images"][~is_val], "train_y": labels[~is_val],
        "val_x": data["train_images"][is_val], "val_y": labels[is_val],
        "test_x": data["test_images"], "test_y": data["test_labels"],
        "mean": norm["mean"], "std": norm["std"],
    }


# ---------------------------------------------------------------- datasets

def to_chw_tensor(images_uint8):
    """(N, H, W, 3) uint8 numpy -> (N, 3, H, W) uint8 tensor."""
    return torch.from_numpy(images_uint8).permute(0, 3, 1, 2).contiguous()


class SignDataset(Dataset):
    """Holds uint8 images in memory; applies the transform pipeline per item.

    Pipeline (decisions 5, 11, 13):
      uint8 -> [affine] -> float [0,1] -> [one targeted corruption, p=0.5]
            -> round to 8-bit -> normalize
    """

    def __init__(self, images_chw_uint8, labels, mean, std, augment_cfg=None,
                 corruption_ranges=None, train=False):
        self.images = images_chw_uint8
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.normalize = v2.Normalize(mean, std)
        self.train = train
        self.affine = None
        self.corrupt_names = []
        if train and augment_cfg is not None:
            self.affine = v2.RandomAffine(
                degrees=augment_cfg["rotate_deg"],
                translate=(augment_cfg["translate"], augment_cfg["translate"]),
                scale=tuple(augment_cfg["scale"]),
            )
            self.corrupt_prob = augment_cfg["corrupt_prob"]
            self.corrupt_names = list(augment_cfg.get("corruptions") or [])
            self.corruption_ranges = corruption_ranges

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i]
        if self.affine is not None:
            x = self.affine(x)
        x = x.float() / 255.0
        if self.corrupt_names and torch.rand(1).item() < self.corrupt_prob:
            x = corruptions.random_training_corruption(
                x, self.corrupt_names, self.corruption_ranges)
            x = corruptions.round_to_8bit(x)
        return self.normalize(x), self.labels[i]


def make_loader(images_uint8_nhwc, labels, mean, std, batch_size, train=False,
                augment_cfg=None, corruption_ranges=None, seed=0, num_workers=0):
    ds = SignDataset(to_chw_tensor(images_uint8_nhwc), labels, mean, std,
                     augment_cfg=augment_cfg, corruption_ranges=corruption_ranges,
                     train=train)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, generator=gen,
                      num_workers=num_workers)


# ---------------------------------------------------------------- Stage 1 script

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results = Path(cfg["paths"]["results"])
    figures = Path(cfg["paths"]["figures"])
    figures.mkdir(parents=True, exist_ok=True)

    if not (Path(cfg["paths"]["cache"]) / "test_labels.npy").exists():
        build_cache(cfg)
    data = load_cache(cfg)
    meta = data["train_meta"]

    is_val = split_by_track(meta, cfg["data"]["val_track_fraction"], cfg["seed"])
    check_no_track_overlap(meta, is_val)
    split = meta[["path", "label", "track_id", "frame"]].copy()
    split["split"] = np.where(is_val, "val", "train")
    split.to_csv(results / "split.csv", index=False)

    mean, std = channel_stats(data["train_images"][~is_val])
    with open(results / "norm_stats.json", "w") as f:
        json.dump({"mean": mean, "std": std, "computed_on": "train split only"}, f, indent=2)

    counts = pd.DataFrame({
        "train_images": split[~is_val].groupby("label").size(),
        "val_images": split[is_val].groupby("label").size(),
        "train_tracks": split[~is_val].groupby("label")["track_id"].nunique(),
        "val_tracks": split[is_val].groupby("label")["track_id"].nunique(),
        "test_images": pd.Series(data["test_labels"]).value_counts().sort_index(),
    }).fillna(0).astype(int)
    counts.index.name = "class"
    counts.to_csv(results / "class_counts.csv")

    summary = {
        "train_images": int((~is_val).sum()),
        "val_images": int(is_val.sum()),
        "test_images": int(len(data["test_labels"])),
        "train_tracks": int(split.loc[~is_val, "track_id"].nunique()),
        "val_tracks": int(split.loc[is_val, "track_id"].nunique()),
        "track_overlap": 0,
        "min_val_tracks_per_class": int(counts["val_tracks"].min()),
        "min_train_images_per_class": int(counts["train_images"].min()),
        "max_train_images_per_class": int(counts["train_images"].max()),
        "frames_per_track": sorted(meta.groupby("track_id").size().unique().tolist()),
    }
    with open(results / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    from src import plots
    plots.class_counts(counts, figures / "class_counts.png")
    plots.sample_grid(data["train_images"], meta["label"].to_numpy(),
                      figures / "sample_grid.png")

    print(json.dumps(summary, indent=2))
    print(counts.to_string())


if __name__ == "__main__":
    main()
