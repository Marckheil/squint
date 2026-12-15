"""All figures. Each function saves one PNG."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def class_counts(counts, path):
    """Stacked bar of train/val images per class."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(counts.index, counts["train_images"], label="train")
    ax.bar(counts.index, counts["val_images"], bottom=counts["train_images"], label="val")
    ax.set_xlabel("class id")
    ax.set_ylabel("images")
    ax.set_title("GTSRB training images per class (split by track)")
    ax.set_xticks(counts.index)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend()
    _save(fig, path)


def sample_grid(images_nhwc, labels, path, per_row=11):
    """One example image per class."""
    classes = np.unique(labels)
    rows = int(np.ceil(len(classes) / per_row))
    fig, axes = plt.subplots(rows, per_row, figsize=(per_row * 1.1, rows * 1.25))
    for ax in axes.flat:
        ax.axis("off")
    for ax, c in zip(axes.flat, classes):
        idx = np.flatnonzero(labels == c)
        ax.imshow(images_nhwc[idx[len(idx) // 2]])
        ax.set_title(str(c), fontsize=8)
    _save(fig, path)


def training_curves(history, path, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history["epoch"], history["train_loss"], label="train")
    ax1.plot(history["epoch"], history["val_loss"], label="val")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross-entropy loss")
    ax1.legend()
    ax2.plot(history["epoch"], history["train_acc"], label="train")
    ax2.plot(history["epoch"], history["val_acc"], label="val")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.legend()
    fig.suptitle(title)
    _save(fig, path)


def severity_curves(summary, path, title, models=None):
    """Accuracy vs severity, one line per corruption (and per model if several).

    summary: DataFrame with columns model, corruption, severity, accuracy.
    Clean accuracy is drawn as severity 0.
    """
    models = models or list(summary["model"].unique())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = dict(zip(["blur", "darkness", "noise", "occlusion"],
                      ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
    styles = ["-", "--", ":"]
    for m_i, model in enumerate(models):
        s = summary[summary["model"] == model]
        clean = s.loc[s["corruption"] == "clean", "accuracy"].item()
        for name, color in colors.items():
            c = s[s["corruption"] == name].sort_values("severity")
            ax.plot([0] + c["severity"].tolist(), [clean] + c["accuracy"].tolist(),
                    marker="o", color=color, linestyle=styles[m_i % 3],
                    label=f"{name} ({model})" if len(models) > 1 else name)
    ax.set_xlabel("severity (0 = clean)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.01)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def corruption_examples(rows, path):
    """rows: list of (label, list of (title, image_hwc_uint8))."""
    n_cols = max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(n_cols * 1.3, len(rows) * 1.4))
    axes = np.atleast_2d(axes)
    for r, (label, images) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(images):
                title, img = images[c]
                ax.imshow(img)
                ax.set_title(title, fontsize=7)
        axes[r, 0].text(-8, 24, label, ha="right", va="center", fontsize=8)
    _save(fig, path)


def confusion(cm, path, title):
    fig, ax = plt.subplots(figsize=(8, 7))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title)
    ax.set_xticks(range(0, cm.shape[0], 2))
    ax.set_yticks(range(0, cm.shape[0], 2))
    ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalized")
    _save(fig, path)


def image_grid(images_nhwc, titles, path, per_row=8):
    rows = int(np.ceil(len(images_nhwc) / per_row))
    fig, axes = plt.subplots(rows, per_row, figsize=(per_row * 1.3, rows * 1.5))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, t in zip(axes.flat, images_nhwc, titles):
        ax.imshow(img)
        ax.set_title(t, fontsize=7)
    _save(fig, path)


def before_after(table, path, split="test"):
    """Bar chart of augmented minus baseline with 95% CI per condition.

    table: DataFrame with columns condition, diff, ci_low, ci_high, headline.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(table))
    colors = ["tab:purple" if h else "tab:gray" for h in table["headline"]]
    err = np.vstack([table["diff"] - table["ci_low"], table["ci_high"] - table["diff"]])
    ax.barh(y, table["diff"] * 100, xerr=err * 100, color=colors, capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(table["condition"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("accuracy change, augmented minus baseline (points, 95% paired bootstrap CI)")
    ax.set_title(f"{split} set: effect of targeted augmentation (purple = headline metric)")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, path)
