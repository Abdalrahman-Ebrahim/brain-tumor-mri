import base64
import io
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import matplotlib
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data.dataset import CLASS_NAMES
from src.data.preprocessing import IMG_SIZE, get_eval_transform
from src.explain.gradcam import GradCAM
from src.models.resnet import build_resnet18

MODEL_PATH = PROJECT_ROOT / "models" / "best_resnet18.pth"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.json"
WEB_DIR = PROJECT_ROOT / "web"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/png", "image/jpeg"}

state = {}


@asynccontextmanager
async def lifespan(app):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_resnet18(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device).eval()
    state["model"] = model
    state["device"] = device
    yield
    state.clear()


app = FastAPI(title="Brain Tumor MRI Classification", version="1.0.0", lifespan=lifespan)


def make_overlay(pil_image, cam):
    base = np.array(pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    blended = 0.6 * base + 0.4 * heat
    return Image.fromarray((np.clip(blended, 0, 1) * 255).astype(np.uint8))


@app.get("/api/health")
def health():
    return {"status": "ok", "device": state["device"].type}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Only PNG and JPEG images are supported.")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 10 MB.")

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception:
        raise HTTPException(status_code=400, detail="The file could not be read as an image.")

    model, device = state["model"], state["device"]
    tensor = get_eval_transform()(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    pred_idx = int(probs.argmax())

    gradcam = GradCAM(model, target_layer=model.layer4[-1])
    cam, _, _ = gradcam(tensor, class_idx=pred_idx)
    overlay = make_overlay(image, cam)

    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG")

    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
        "image_size": [image.width, image.height],
        "gradcam_png": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


@app.get("/api/comparison")
def comparison():
    if not COMPARISON_PATH.exists():
        raise HTTPException(status_code=404, detail="Comparison data is not available yet.")
    return JSONResponse(json.loads(COMPARISON_PATH.read_text(encoding="utf-8")))


# Mounted last so the API routes above take precedence over static files.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")