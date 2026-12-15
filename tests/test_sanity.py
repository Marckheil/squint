"""Sanity tests (spec section 7). Run: python -m pytest tests/ -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src import corruptions
from src.data import load_config, split_by_track
from src.model import SmallCNN, count_parameters
from src.stats import paired_bootstrap

CFG = load_config("configs/default.yaml")
SPLIT_FILE = Path(CFG["paths"]["results"]) / "split.csv"


@pytest.mark.skipif(not SPLIT_FILE.exists(), reason="run src.data first")
def test_saved_split_has_no_track_overlap():
    split = pd.read_csv(SPLIT_FILE)
    train = set(split.loc[split["split"] == "train", "track_id"])
    val = set(split.loc[split["split"] == "val", "track_id"])
    assert train and val
    assert not (train & val)
    # every class appears on both sides
    assert split.groupby("label")["split"].nunique().min() == 2


def test_split_function_on_toy_data():
    meta = pd.DataFrame({"label": [0] * 6 + [1] * 6,
                         "track_id": ["a", "a", "b", "b", "c", "c",
                                      "d", "d", "e", "e", "f", "f"]})
    is_val = split_by_track(meta, 0.2, seed=0)
    for t in meta["track_id"].unique():
        assert len(set(is_val[meta["track_id"] == t])) == 1  # whole track on one side
    assert is_val[meta["label"] == 0].any() and is_val[meta["label"] == 1].any()


def test_model_shape_and_parameter_count():
    model = SmallCNN()
    assert model(torch.zeros(4, 3, 48, 48)).shape == (4, 43)
    assert count_parameters(model) == 291_659


@pytest.mark.parametrize("name", corruptions.NAMES)
@pytest.mark.parametrize("severity", [1, 5])
def test_corruptions_stay_in_range_and_are_reproducible(name, severity):
    images = torch.randint(0, 256, (6, 3, 48, 48), dtype=torch.uint8)
    a = corruptions.corrupt_set(images, name, severity, CFG["corruptions"])
    b = corruptions.corrupt_set(images, name, severity, CFG["corruptions"])
    assert a.dtype == torch.uint8           # rounded to 8-bit, so within [0, 255]
    assert torch.equal(a, b)                # same seed -> identical images
    x = images.float() / 255
    value = CFG["corruptions"][name][severity - 1]
    out = corruptions.apply(x[0], name, value, torch.Generator().manual_seed(0))
    assert out.min() >= 0 and out.max() <= 1


def test_training_corruption_stays_in_range():
    torch.manual_seed(0)
    ranges = corruptions.training_ranges(CFG["corruptions"])
    for _ in range(20):
        out = corruptions.random_training_corruption(torch.rand(3, 48, 48),
                                                     corruptions.NAMES, ranges)
        assert out.min() >= 0 and out.max() <= 1


def test_bootstrap_of_model_against_itself_is_zero():
    correct = np.random.default_rng(0).integers(0, 2, 500)
    diff, low, high = paired_bootstrap(correct, correct, n_resamples=200)
    assert diff == 0 and low == 0 and high == 0


def test_cluster_bootstrap_self_zero_and_wider_than_images():
    from src.stats import cluster_paired_bootstrap
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), 20)           # 50 "tracks" of 20 near-copies
    track_effect = rng.integers(0, 2, 50)           # each track all right or all wrong
    a = np.repeat(track_effect, 20).astype(float)
    b = np.repeat(rng.integers(0, 2, 50), 20).astype(float)
    assert cluster_paired_bootstrap(a, a, groups, 200) == (0.0, 0.0, 0.0)
    _, lo_i, hi_i = paired_bootstrap(a, b, 500)
    _, lo_c, hi_c = cluster_paired_bootstrap(a, b, groups, 500)
    assert (hi_c - lo_c) > 2 * (hi_i - lo_i)        # correlated copies: image CI far too narrow


@pytest.mark.skipif(not Path("demo/samples.npz").exists(), reason="run src.demo --build-samples")
def test_demo_images_match_evaluation_corruptions():
    from src import demo
    from src.data import to_chw_tensor
    images, _, test_index, _, _ = demo.load_assets()
    for name, sev in [("noise", 4), ("occlusion", 5), ("blur", 2)]:
        x = demo.corrupted_image(images[3], test_index[3], name, sev)
        # corrupt_set seeds by position, so place the image at its test-set index
        batch = torch.zeros(int(test_index[3]) + 1, 3, 48, 48, dtype=torch.uint8)
        batch[-1] = to_chw_tensor(images[3:4])[0]
        ref = corruptions.corrupt_set(batch, name, sev, CFG["corruptions"])[-1]
        assert torch.equal((x * 255).round().to(torch.uint8), ref)
