import sys
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import spaces
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

from src.data.dataset import CLASS_NAMES
from src.data.preprocessing import IMG_SIZE, get_eval_transform
from src.explain.gradcam import GradCAM
from src.models.resnet import build_resnet18

MODEL_PATH = PROJECT_ROOT / "models" / "best_resnet18.pth"
LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No tumor",
    "pituitary": "Pituitary",
}

model = build_resnet18(num_classes=len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()


@spaces.GPU
def predict(image):
    if image is None:
        return None, None, None

    pil_image = Image.fromarray(image).convert("RGB")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    tensor = get_eval_transform()(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    pred_idx = int(probs.argmax())

    cam, _, _ = GradCAM(model, target_layer=model.layer4[-1])(tensor, class_idx=pred_idx)

    base = np.array(pil_image.resize((IMG_SIZE, IMG_SIZE))) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    overlay = (np.clip(0.6 * base + 0.4 * heat, 0, 1) * 255).astype(np.uint8)

    summary = f"### Prediction: {LABELS[CLASS_NAMES[pred_idx]]}\nConfidence: {probs[pred_idx] * 100:.1f}%"
    probabilities = {LABELS[c]: float(p) for c, p in zip(CLASS_NAMES, probs)}
    return summary, probabilities, overlay


with gr.Blocks(title="Brain Tumor MRI Classification") as demo:
    gr.Markdown(
        "# Brain Tumor MRI Classification\n"
        "Research prototype only, not for medical diagnosis."
    )
    with gr.Row():
        with gr.Column():
            scan = gr.Image(type="numpy", label="MRI scan")
            run = gr.Button("Analyze", variant="primary")
        with gr.Column():
            summary = gr.Markdown()
            probabilities = gr.Label(num_top_classes=4, label="Class probabilities")
            gradcam_view = gr.Image(label="Grad-CAM")

    run.click(
        predict,
        inputs=scan,
        outputs=[summary, probabilities, gradcam_view],
        api_name="predict",
    )

demo.queue().launch(server_name="0.0.0.0", server_port=7860)