"""Make the README GIF from the demo's own render() function, so it matches the app exactly.

    python -m src.make_gif

Frames: for test images #6 (the app's default), #1 and #2 of the fixed random sample (a fixed rule,
not hand-picked), sweep noise and then occlusion from severity 0 to 5, i.e. the same frames you see
in the app when you drag the severity slider.
"""
from pathlib import Path

from src.demo import ROOT, render

IMAGES = [6, 1, 2]                     # 1-based, as numbered in the app
CORRUPTIONS = ["noise", "occlusion"]
OUT = ROOT / "results" / "figures" / "demo.gif"


def main():
    frames, durations = [], []
    for image_number in IMAGES:
        for corruption in CORRUPTIONS:
            for severity in range(6):
                frames.append(render(image_number - 1, corruption, severity))
                durations.append(1800 if severity in (0, 5) else 800)  # linger on clean and worst
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=True)
    print(f"saved {OUT} ({len(frames)} frames, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
