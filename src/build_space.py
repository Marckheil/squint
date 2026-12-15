"""Build the public demo as a free static Hugging Face Space.

    python -m src.build_space ../squint-space

Hosting a live Gradio app on Hugging Face needs a paid plan, but static Spaces are free. The app's
controls only allow 60 images x 21 settings (clean + 4 corruptions x 5 severities), so this script
pre-renders all 1,260 views with src.demo.render(), the same function the local app (app.py) and the
README GIF use. The page shows the exact frame the live app would show for the chosen controls.
"""
import shutil
import sys
from pathlib import Path

from src import corruptions
from src.demo import N_SAMPLES, render

ROOT = Path(__file__).resolve().parent.parent
CORRUPTIONS = ["noise", "occlusion", "darkness", "blur"]  # same order as app.py

README = """---
title: Squint
emoji: 🚦
colorFrom: red
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Does a traffic-sign CNN still see the sign under noise?
---

# Squint: traffic-sign classifier robustness demo

Pick a test image, a corruption (noise, occlusion, darkness, blur) and a severity, and compare three
small CNNs trained from scratch on GTSRB (43 classes):

- **Baseline**: 94.5% clean test accuracy, but 16.6% under the heaviest noise.
- **Fix**: trained with targeted noise and occlusion augmentation (severities 1-5).
- **Gentler fix**: the same augmentation limited to severities 1-3.

Every view was rendered ahead of time by the project's demo code from the real models (60 images x
21 settings), so this page shows exactly what the live app (`python app.py` in the repo) shows.
Images are a fixed random sample of 60 GTSRB test images; each corrupted image is identical to the one
the models were scored on, and the grey line under each model is its measured accuracy for that
condition over all 12,630 test images.

Full project, method and statistics: https://github.com/Marckheil/squint

Data: German Traffic Sign Recognition Benchmark (GTSRB). J. Stallkamp, M. Schlipsing, J. Salmen,
C. Igel. "Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition."
Neural Networks, 2012.
"""

INDEX = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Squint demo</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; max-width: 1200px; margin: 24px auto; padding: 0 16px; color: #222; }
  h1 { font-size: 1.5rem; margin-bottom: 4px; }
  p { margin: 6px 0; line-height: 1.4; }
  .controls { display: flex; flex-wrap: wrap; gap: 24px; align-items: end; margin: 18px 0; padding: 14px; background: #f5f5f5; border-radius: 8px; }
  .control { display: flex; flex-direction: column; gap: 6px; font-size: 0.9rem; }
  .control label.title { font-weight: 600; }
  input[type=range] { width: 220px; }
  button { padding: 8px 14px; border: 1px solid #bbb; border-radius: 6px; background: white; cursor: pointer; }
  img#frame { width: 100%; height: auto; border: 1px solid #eee; border-radius: 6px; }
  .muted { color: #666; font-size: 0.85rem; }
</style>
</head>
<body>
<h1>Squint: does the classifier still see the sign?</h1>
<p>Pick a test image, choose a corruption, and drag the severity slider.
Green bar = true class, red = a wrong top prediction. Images are a fixed random sample of the test set.
The grey line under each model is its accuracy over <b>all 12,630 test images</b> for that condition.</p>

<div class="controls">
  <div class="control">
    <label class="title" for="image">Test image: <span id="imageValue">6</span></label>
    <input type="range" id="image" min="1" max="__N__" step="1" value="6">
  </div>
  <div class="control">
    <span class="title">Corruption (noise and occlusion were trained on; darkness and blur were not)</span>
    <div id="corruptions">__RADIOS__</div>
  </div>
  <div class="control">
    <label class="title" for="severity">Severity (0 = clean): <span id="severityValue">0</span></label>
    <input type="range" id="severity" min="0" max="5" step="1" value="0">
  </div>
  <button id="shuffle">Random image</button>
</div>

<img id="frame" alt="Sign image and the three models' top-5 predictions">
<p class="muted">Every view was rendered ahead of time by the project's demo code from the real models, so
it is exactly what the live app shows. Code, method and statistics:
<a href="https://github.com/Marckheil/squint">github.com/Marckheil/squint</a>.</p>

<script>
  const image = document.getElementById("image");
  const severity = document.getElementById("severity");
  const frame = document.getElementById("frame");
  function corruption() { return document.querySelector("input[name=corruption]:checked").value; }
  function path(img, corr, sev) {
    const i = String(img).padStart(2, "0");
    return sev === 0 ? `frames/${i}_clean.webp` : `frames/${i}_${corr}_${sev}.webp`;
  }
  function update() {
    const img = Number(image.value), sev = Number(severity.value), corr = corruption();
    document.getElementById("imageValue").textContent = img;
    document.getElementById("severityValue").textContent = sev;
    frame.src = path(img, corr, sev);
    for (let s = 0; s <= 5; s++) { new Image().src = path(img, corr, s); }  // preload the slider's range
  }
  image.addEventListener("input", update);
  severity.addEventListener("input", update);
  document.querySelectorAll("input[name=corruption]").forEach(r => r.addEventListener("change", update));
  document.getElementById("shuffle").addEventListener("click", () => {
    image.value = 1 + Math.floor(Math.random() * __N__); update();
  });
  update();
</script>
</body>
</html>
"""


def main():
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "squint-space").resolve()
    if target.exists():
        shutil.rmtree(target)
    frames = target / "frames"
    frames.mkdir(parents=True)
    assert sorted(CORRUPTIONS) == sorted(corruptions.NAMES)
    for sample in range(N_SAMPLES):
        stem = f"{sample + 1:02d}"
        render(sample, "noise", 0).save(frames / f"{stem}_clean.webp", quality=85)
        for corruption in CORRUPTIONS:
            for severity in range(1, 6):
                render(sample, corruption, severity).save(
                    frames / f"{stem}_{corruption}_{severity}.webp", quality=85)
        print(f"rendered image {sample + 1}/{N_SAMPLES}", flush=True)
    radios = "".join(
        f'<label><input type="radio" name="corruption" value="{c}"{" checked" if i == 0 else ""}> {c}</label> '
        for i, c in enumerate(CORRUPTIONS))
    (target / "index.html").write_text(INDEX.replace("__N__", str(N_SAMPLES)).replace("__RADIOS__", radios))
    (target / "README.md").write_text(README)
    n = len(list(frames.iterdir()))
    size = sum(f.stat().st_size for f in frames.iterdir()) / 1e6
    print(f"static Space written to {target}: {n} frames, {size:.1f} MB")


if __name__ == "__main__":
    main()
