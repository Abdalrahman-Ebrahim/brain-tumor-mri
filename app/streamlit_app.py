import io
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data.dataset import CLASS_NAMES
from src.data.preprocessing import IMG_SIZE, get_eval_transform
from src.explain.gradcam import GradCAM
from src.models.resnet import build_resnet18

MODEL_PATH = PROJECT_ROOT / "models" / "best_resnet18.pth"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.json"
LOW_CONFIDENCE = 0.70


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_resnet18(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device).eval()
    return model, device


@st.cache_data
def load_comparison():
    if not COMPARISON_PATH.exists():
        return None
    with open(COMPARISON_PATH) as f:
        return json.load(f)


def predict(model, device, pil_image):
    tensor = get_eval_transform()(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    return tensor, probs


def explain(model, tensor, class_idx):
    gradcam = GradCAM(model, target_layer=model.layer4[-1])
    cam, _, _ = gradcam(tensor, class_idx=class_idx)
    return cam


def make_overlay(pil_image, cam):
    base = np.array(pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    blended = 0.6 * base + 0.4 * heat
    return Image.fromarray((np.clip(blended, 0, 1) * 255).astype(np.uint8))


def plot_confusion(cm, title):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.tight_layout()
    return fig


def render_comparison(data):
    cnn, resnet = data["CNN"], data["ResNet18"]
    gap = (resnet["accuracy"] - cnn["accuracy"]) * 100
    wins = sum(
        resnet["per_class"][c]["f1-score"] > cnn["per_class"][c]["f1-score"]
        for c in CLASS_NAMES
    )

    st.subheader("Overall accuracy on the test set")
    col_cnn, col_resnet = st.columns(2)
    col_cnn.metric("Baseline CNN", f"{cnn['accuracy'] * 100:.2f}%")
    col_resnet.metric(
        "ResNet18 (deployed model)",
        f"{resnet['accuracy'] * 100:.2f}%",
        f"{gap:+.2f} points",
    )

    if gap > 0:
        st.success(
            f"ResNet18 is the stronger model. It outperforms the baseline CNN by "
            f"{gap:.1f} percentage points and achieves a higher F1-score in "
            f"{wins} of {len(CLASS_NAMES)} classes."
        )
    else:
        st.warning("The baseline CNN matched or exceeded ResNet18 on this test set.")

    st.subheader("Per-class performance")
    rows = [
        {
            "Class": c,
            "CNN Recall": cnn["per_class"][c]["recall"],
            "ResNet18 Recall": resnet["per_class"][c]["recall"],
            "CNN F1-score": cnn["per_class"][c]["f1-score"],
            "ResNet18 F1-score": resnet["per_class"][c]["f1-score"],
        }
        for c in CLASS_NAMES
    ]
    st.dataframe(pd.DataFrame(rows).set_index("Class").style.format("{:.4f}"))

    st.subheader("F1-score by class")
    cnn_f1 = [cnn["per_class"][c]["f1-score"] for c in CLASS_NAMES]
    resnet_f1 = [resnet["per_class"][c]["f1-score"] for c in CLASS_NAMES]
    x = np.arange(len(CLASS_NAMES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - width / 2, cnn_f1, width, label="Baseline CNN")
    ax.bar(x + width / 2, resnet_f1, width, label="ResNet18")
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-score")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Confusion matrices")
    col_cm_cnn, col_cm_resnet = st.columns(2)
    with col_cm_cnn:
        fig = plot_confusion(cnn["confusion_matrix"], "Baseline CNN")
        st.pyplot(fig)
        plt.close(fig)
    with col_cm_resnet:
        fig = plot_confusion(resnet["confusion_matrix"], "ResNet18")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Why ResNet18 performs better")
    st.markdown(
        """
- **Transfer learning:** the model starts from weights learned on ImageNet, so it already recognizes edges, textures, and shapes. The baseline CNN had to learn these from only 4,760 images.
- **Residual connections:** skip connections let gradients flow through a deeper network, which makes training more stable.
- **Learning-rate schedule:** cosine decay reduced the validation oscillations we observed with the baseline.
"""
    )

    st.caption(
        "Fairness note: both models use the same data split and the same test set. "
        "The baseline CNN was trained from scratch with a fixed learning rate and no schedule, "
        "and its weights come from its best validation epoch. The comparison shows the benefit "
        "of transfer learning on this dataset; it does not claim that CNNs are inherently weaker."
    )


st.set_page_config(page_title="Brain Tumor MRI Classifier", layout="wide")
st.title("Brain Tumor MRI Classification")
st.caption("ResNet18 with transfer learning | Classes: glioma, meningioma, notumor, pituitary")

model, device = load_model()
tab_analyze, tab_comparison = st.tabs(["Analyze MRI", "Model Comparison"])

with tab_analyze:
    uploaded = st.file_uploader("Upload a brain MRI image", type=["png", "jpg", "jpeg"])

    if uploaded is None:
        st.info("Upload an MRI image to start the analysis.")
    else:
        image = Image.open(uploaded)
        tensor, probs = predict(model, device, image)
        pred_idx = int(probs.argmax())
        predicted_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        cam = explain(model, tensor, pred_idx)
        overlay = make_overlay(image, cam)

        col_original, col_gradcam, col_result = st.columns(3)

        with col_original:
            st.image(image, caption="Uploaded MRI")

        with col_gradcam:
            st.image(overlay, caption=f"Grad-CAM for {predicted_class}")

        with col_result:
            st.metric("Prediction", predicted_class, f"{confidence * 100:.1f}% confidence")
            if confidence < LOW_CONFIDENCE:
                st.warning("Low confidence. Treat this result with caution.")
            st.bar_chart(pd.DataFrame({"Probability": probs}, index=CLASS_NAMES))

        st.subheader("Download results")
        csv_row = {
            "file": uploaded.name,
            "prediction": predicted_class,
            "confidence": round(confidence, 4),
        }
        csv_row.update({f"p_{name}": round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)})
        csv_bytes = pd.DataFrame([csv_row]).to_csv(index=False).encode("utf-8")

        png_buffer = io.BytesIO()
        overlay.save(png_buffer, format="PNG")

        dl_csv, dl_png = st.columns(2)
        with dl_csv:
            st.download_button("Download CSV", csv_bytes, file_name="prediction.csv", mime="text/csv")
        with dl_png:
            st.download_button(
                "Download Grad-CAM image", png_buffer.getvalue(),
                file_name="gradcam.png", mime="image/png",
            )

with tab_comparison:
    comparison = load_comparison()
    if comparison is None:
        st.info(
            "Comparison data not found. Run the 'Save Model Comparison' cell in "
            "notebooks/05_evaluation.ipynb to generate reports/model_comparison.json."
        )
    else:
        render_comparison(comparison)