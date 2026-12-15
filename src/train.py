"""Train SmallCNN.

    python -m src.train --config configs/default.yaml --mode baseline --seed 42
    python -m src.train --config configs/default.yaml --mode augmented --seed 42

Both modes share everything (split, architecture, epochs, schedule, checkpoint rule).
The only difference: augmented mode adds the targeted corruptions listed in
config augment.corruptions (decision 13).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src import corruptions, plots
from src.data import get_device, load_config, load_split, make_loader
from src.model import SmallCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over loader. Trains if an optimizer is given, else just evaluates."""
    training = optimizer is not None
    model.train(training)  # switches dropout and BatchNorm behavior
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--mode", choices=["baseline", "augmented"], required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="override, for smoke tests")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE",
                        help="override config values, e.g. train.weight_decay=0.05")
    args = parser.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=")
        section, name = key.split(".")
        cfg[section][name] = yaml.safe_load(value)
    seed = args.seed if args.seed is not None else cfg["seed"]
    epochs = args.epochs or cfg["train"]["epochs"]
    run_name = args.run_name or f"{args.mode}_seed{seed}"
    results = Path(cfg["paths"]["results"])
    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    augment_cfg = dict(cfg["augment"])
    if args.mode == "baseline":
        augment_cfg["corruptions"] = []
    elif not augment_cfg["corruptions"]:
        raise SystemExit("augmented mode needs augment.corruptions set in the config (Stage 4)")

    set_seed(seed)
    device = get_device()
    d = load_split(cfg)
    train_loader = make_loader(
        d["train_x"], d["train_y"], d["mean"], d["std"], cfg["train"]["batch_size"],
        train=True, augment_cfg=augment_cfg,
        corruption_ranges=corruptions.training_ranges(
            cfg["corruptions"], augment_cfg.get("train_max_severity", 5)),
        seed=seed, num_workers=cfg["train"]["num_workers"])
    val_loader = make_loader(d["val_x"], d["val_y"], d["mean"], d["std"],
                             batch_size=512)

    model = SmallCNN(dropout=cfg["train"]["dropout"]).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["train"].get("label_smoothing", 0.0))
    weight_decay = cfg["train"].get("weight_decay", 0.0)
    if weight_decay > 0:  # AdamW: weight decay applied directly to weights, not via the gradient
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                      weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"{run_name}: device={device}, train={len(d['train_y'])}, val={len(d['val_y'])}, "
          f"epochs={epochs}, targeted corruptions={augment_cfg['corruptions']}, train cfg={cfg['train']}, augment cfg={augment_cfg}")
    history, best_acc = [], -1.0
    for epoch in range(1, epochs + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step()
        seconds = time.time() - start
        history.append(dict(epoch=epoch, lr=lr, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc, seconds=seconds))
        saved = ""
        if val_acc > best_acc:  # decision 9: keep best clean val accuracy
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_acc": val_acc,
                        "mode": args.mode, "seed": seed,
                        "corruptions": augment_cfg["corruptions"],
                        "mean": d["mean"], "std": d["std"], "train_cfg": cfg["train"],
                        "augment_cfg": augment_cfg},
                       ckpt_dir / f"{run_name}.pt")
            saved = "  *saved"
        print(f"epoch {epoch:2d}  lr {lr:.5f}  train loss {train_loss:.4f} acc {train_acc:.4f}  "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}  {seconds:.1f}s{saved}", flush=True)

    hist = pd.DataFrame(history)
    hist.to_csv(results / f"{run_name}_history.csv", index=False)
    best = hist.loc[hist["val_acc"].idxmax()]
    summary = {"run": run_name, "best_epoch": int(best["epoch"]),
               "best_val_acc": float(best["val_acc"]),
               "final_train_acc": float(hist["train_acc"].iloc[-1]),
               "mean_seconds_per_epoch": float(hist["seconds"].mean()),
               "device": str(device), "train_cfg": cfg["train"], "augment_cfg": augment_cfg}
    with open(results / f"{run_name}_train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    plots.training_curves(hist, Path(cfg["paths"]["figures"]) / f"{run_name}_curves.png",
                          f"{run_name}: loss and accuracy per epoch")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
