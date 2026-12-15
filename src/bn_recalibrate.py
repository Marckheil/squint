"""Follow-up F1: recompute BatchNorm running statistics on clean training images.

    python -m src.bn_recalibrate --models augmented_seed42 baseline_seed42

Hypothesis (decision 13): the augmented model loses clean accuracy partly because its BatchNorm
running mean/variance were averaged over a mix of clean and heavily corrupted batches. If so,
re-estimating them on clean images only (no weights change) should recover clean accuracy,
probably at some cost in robustness. Doing the same to the baseline is the control: its stats
already come from clean-ish data, so it should barely change.

Only BatchNorm buffers change. Saves <name>_bnclean.pt next to the original checkpoint.
"""
import argparse
from pathlib import Path

import torch
from torchvision.transforms import v2

from src.data import get_device, load_config, load_split, to_chw_tensor
from src.evaluate import load_model


@torch.no_grad()
def recalibrate(model, images_uint8, mean, std, device, batch_size=512):
    bn_layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None  # None = exact cumulative average over all batches seen
    model.train()  # BN updates running stats only in train mode; no optimizer, so weights stay fixed
    normalize = v2.Normalize(mean, std)
    for i in range(0, len(images_uint8), batch_size):
        model(normalize(images_uint8[i:i + batch_size].float() / 255.0).to(device))
    for bn in bn_layers:
        bn.momentum = 0.1  # restore the default
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    device = get_device()
    train_images = to_chw_tensor(load_split(cfg)["train_x"])  # clean, no augmentation

    for name in args.models:
        model, ckpt = load_model(ckpt_dir / f"{name}.pt", device)
        weights_before = {k: v.clone() for k, v in model.state_dict().items()
                          if "running" not in k and "num_batches" not in k}
        recalibrate(model, train_images, ckpt["mean"], ckpt["std"], device)
        after = model.state_dict()
        assert all(torch.equal(v, after[k]) for k, v in weights_before.items()), \
            "only BatchNorm running stats may change"
        ckpt = dict(ckpt, state_dict=model.state_dict(), bn_recalibrated_on="clean train split")
        torch.save(ckpt, ckpt_dir / f"{name}_bnclean.pt")
        print(f"saved {name}_bnclean.pt")


if __name__ == "__main__":
    main()
