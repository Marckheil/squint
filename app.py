"""Interactive demo: corrupt a traffic sign and watch three models respond.

    pip install -r requirements-demo.txt
    python app.py            # then open http://127.0.0.1:7860

Uses the committed checkpoints and a fixed random sample of 60 test images (demo/samples.npz).
Every corrupted image is byte-identical to the one used in the test evaluation, and the accuracy
under each model is its measured test accuracy for that condition (results/), not a demo number.
"""
import random

import gradio as gr

from src.demo import N_SAMPLES, render

DESCRIPTION = """
# Squint: does the classifier still see the sign?
Pick a test image, choose a corruption, and drag the severity slider.
Green bar = true class, red = a wrong top prediction. Images are a fixed random sample of the test set.
The grey line under each model is its accuracy over **all 12,630 test images** for that condition.
"""


def update(image_number, corruption, severity):
    return render(int(image_number) - 1, corruption, int(severity))


with gr.Blocks(title="Squint demo") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        image_number = gr.Slider(1, N_SAMPLES, value=6, step=1, label="Test image")
        corruption = gr.Radio(["noise", "occlusion", "darkness", "blur"], value="noise",
                              label="Corruption (noise and occlusion were trained on; darkness and blur were not)")
        severity = gr.Slider(0, 5, value=0, step=1, label="Severity (0 = clean)")
        shuffle = gr.Button("Random image")
    output = gr.Image(type="pil", label="Predictions", show_label=False)

    inputs = [image_number, corruption, severity]
    gr.on([image_number.change, corruption.change, severity.change, demo.load],
          update, inputs, output, api_name="render")
    shuffle.click(lambda: random.randint(1, N_SAMPLES), None, image_number, api_name=False)

if __name__ == "__main__":
    demo.launch()
