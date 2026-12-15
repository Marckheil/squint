"""Assemble the Hugging Face Space for the demo: only the files app.py needs.

    python -m src.build_space ../squint-space

The Space is a separate small repo. Code and model files are copied unchanged from this repo,
so the hosted demo runs the same code, checkpoints and sample images as `python app.py` here.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "app.py",
    "src/__init__.py", "src/demo.py", "src/corruptions.py", "src/model.py",
    "configs/default.yaml",
    "demo/samples.npz",
    "results/test_accuracy_followups.csv",
    "results/checkpoints/baseline_seed42.pt",
    "results/checkpoints/augmented_seed42.pt",
    "results/checkpoints/augmentedsev3_seed42.pt",
]

REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2.2
torchvision>=0.17
numpy
pandas
matplotlib
pyyaml
"""

README = """---
title: Squint
emoji: 🚦
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Does a traffic-sign CNN still see the sign under noise?
---

# Squint: traffic-sign classifier robustness demo

Pick a test image, a corruption (noise, occlusion, darkness, blur) and a severity, and compare three
small CNNs trained from scratch on GTSRB (43 classes):

- **Baseline**: 94.5% clean test accuracy, but 16.6% under the heaviest noise.
- **Fix**: trained with targeted noise and occlusion augmentation (severities 1-5).
- **Gentler fix**: the same augmentation limited to severities 1-3.

Images are a fixed random sample of 60 GTSRB test images. Each corrupted image is identical to the one
the models were scored on, and the grey line under each model is its measured accuracy for that
condition over all 12,630 test images.

Full project, method and statistics: https://github.com/Marckheil/squint

Data: German Traffic Sign Recognition Benchmark (GTSRB). J. Stallkamp, M. Schlipsing, J. Salmen,
C. Igel. "Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition."
Neural Networks, 2012.
"""


def main():
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "squint-space").resolve()
    target.mkdir(parents=True, exist_ok=True)
    for rel in FILES:
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    (target / "requirements.txt").write_text(REQUIREMENTS)
    (target / "README.md").write_text(README)
    (target / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n"
                                           "*.npz filter=lfs diff=lfs merge=lfs -text\n")
    print(f"Space files written to {target}")


if __name__ == "__main__":
    main()
