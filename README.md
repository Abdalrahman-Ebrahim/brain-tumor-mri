<div align="center">

# 🧠 Brain Tumor MRI Classification

**Explainable deep learning for brain tumor detection from MRI scans**

Classify brain MRI scans into four categories, and see exactly which regions drove each decision with Grad-CAM heatmaps.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-brain--tumor--mri--web.vercel.app-0f766e?style=for-the-badge&logo=vercel&logoColor=white)](https://brain-tumor-mri-web.vercel.app)
[![Video Demo](https://img.shields.io/badge/Video%20Demo-YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=XlMD0EZqx4c)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face-Space-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/AbdalrahmanGhanam/brain-tumor-mri)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-95.81%25-2b5bb5?style=for-the-badge)](#-results)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Server-009688?style=flat-square&logo=fastapi&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Space-FF7C00?style=flat-square)
![License](https://img.shields.io/badge/License-Educational-lightgrey?style=flat-square)

> ⚠️ **Disclaimer:** This project is for education and research only. It is **not a medical device** and must not be used for clinical diagnosis.

</div>

---

## 📑 Table of Contents

- [✨ Features](#-features)
- [🖼️ Demo](#️-demo)
- [🧩 How It Works](#-how-it-works)
- [📊 Results](#-results)
- [🔍 Explainability](#-explainability)
- [🏗️ Architecture](#️-architecture)
- [🗂️ Project Structure](#️-project-structure)
- [📦 Dataset](#-dataset)
- [⚙️ Installation](#️-installation)
- [▶️ Run Locally](#️-run-locally)
- [🚀 Deployment](#-deployment)
- [⚠️ Limitations](#️-limitations)
- [🔮 Future Work](#-future-work)
- [👥 Team](#-team)

---

## ✨ Features

- 🎯 **Four-class prediction:** glioma, meningioma, pituitary, and no tumor
- 📈 **Confidence scores** with a probability bar for every class
- 🔥 **Grad-CAM explanations** that highlight the regions behind each prediction
- ⚖️ **Model comparison** between a baseline CNN and ResNet18 on the same test set
- 🌗 **Light and dark themes** with a clean, accessible interface
- 🔌 **Public API** running on Hugging Face Spaces

---

## 🖼️ Demo

🎬 **Video walkthrough:** [Watch on YouTube](https://www.youtube.com/watch?v=XlMD0EZqx4c)

![Prediction result with Grad-CAM explanation](docs/images/prediction.png)

🌐 **Try it live:** [brain-tumor-mri-web.vercel.app](https://brain-tumor-mri-web.vercel.app)

---

## 🧩 How It Works

```
 MRI scan ──► Preprocessing ──► ResNet18 ──► Class probabilities
  (PNG/JPG)    (224×224, norm)   (fine-tuned)        │
                                     │              ▼
                                     └──────► Grad-CAM heatmap
```

1. **Upload** a brain MRI scan (PNG or JPEG, up to 3 MB).
2. **Preprocess** the image to 224×224 with ImageNet normalization.
3. **Predict** the class with a fine-tuned ResNet18.
4. **Explain** the decision with a Grad-CAM heatmap over the last convolutional block.

---

## 📊 Results

Evaluated on a held-out test set of **1,600 images** that were never used for training or model selection.

### 🏆 Overall accuracy

| Model | Test Accuracy |
|---|---|
| Baseline CNN (trained from scratch) | 70.69% |
| **ResNet18 (transfer learning)** | **95.81%** |

### 🎯 ResNet18 per-class performance

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| glioma | 1.0000 | 0.8400 | 0.9130 |
| meningioma | 0.8962 | 0.9925 | 0.9419 |
| notumor | 0.9592 | 1.0000 | 0.9792 |
| pituitary | 0.9901 | 1.0000 | 0.9950 |

> 💡 **Key insight:** glioma has perfect precision but its recall is 84%. Most missed glioma cases were predicted as meningioma or no tumor, which is the main weakness of the model.

---

## 🔍 Explainability

Every prediction comes with a **Grad-CAM** heatmap showing which regions influenced the decision. Warmer colors mean stronger influence.

- ✅ **Correct glioma cases:** the heatmap focuses on the lesion itself, with high confidence.
- ⚠️ **Some misclassified cases:** the heatmap falls on the skull, image borders, or background. This is **shortcut learning**, a known limitation that we report openly.

---

## 🏗️ Architecture

| Layer | Technology |
|---|---|
| 🧠 Model | ResNet18 (ImageNet pretrained, fine-tuned) |
| 🔥 Explainability | Grad-CAM (custom implementation) |
| 🐍 Core | Python 3.11, PyTorch, torchvision |
| ⚡ Inference API | Gradio on Hugging Face Spaces (ZeroGPU) |
| 🌐 Frontend | HTML, Tailwind CSS, Chart.js, Vanilla JavaScript |
| 🔁 Proxy | Vercel serverless function holding the access token |

---

## 🗂️ Project Structure

```
brain-tumor-mri/
├── app.py                 # Hugging Face Space entry point (Gradio)
├── server/
│   └── main.py            # FastAPI server for local runs
├── web/                   # Frontend deployed on Vercel
│   ├── index.html
│   ├── app.js
│   ├── theme.js
│   ├── package.json
│   └── api/predict.js     # Serverless proxy to the Space
├── src/
│   ├── data/              # Dataset loading and preprocessing
│   ├── explain/           # Grad-CAM implementation
│   ├── models/            # CNN and ResNet18 definitions
│   └── training/          # Training loop and evaluation
├── models/                # Trained weights
├── notebooks/             # EDA, training, evaluation, Grad-CAM
├── reports/               # Figures and model comparison data
└── docs/images/           # Screenshots used in this README
```

---

## 📦 Dataset

**Source:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) on Kaggle.

| Split | glioma | meningioma | notumor | pituitary | Total |
|---|---|---|---|---|---|
| Training | 1400 | 1400 | 1400 | 1400 | 5600 |
| Testing | 400 | 400 | 400 | 400 | 1600 |

Download the dataset and place it so the folders look like this:

```
data/raw/
├── Training/
│   ├── glioma/  meningioma/  notumor/  pituitary/
└── Testing/
    ├── glioma/  meningioma/  notumor/  pituitary/
```

---

## ⚙️ Installation

**Requirements:** Python 3.11 and Git.

```bash
git clone https://github.com/Abdalrahman-Ebrahim/brain-tumor-mri.git
cd brain-tumor-mri
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## ▶️ Run Locally

Start the FastAPI server, then open the web interface:

```bash
python -m uvicorn server.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser and upload a scan.

To run the Hugging Face Space interface locally instead:

```bash
python app.py
```

---

## 🚀 Deployment

The project is deployed in two parts:

1. 🤖 **Model server:** a Hugging Face Space running `app.py` on ZeroGPU, which exposes a `/predict` API.
2. 🌐 **Website:** the `web/` folder deployed on Vercel. A serverless function (`web/api/predict.js`) forwards uploads to the Space, and the access token stays on the server.

The Space requires a `models/best_resnet18.pth` file, and the web frontend requires the `HF_TOKEN` environment variable on Vercel.

---

## ⚠️ Limitations

- 📚 **Single public dataset.** Performance on images from other scanners or hospitals is unknown.
- 🧪 **Optimistic validation.** The validation split comes from the training folder, so validation accuracy (98.81%) is higher than test accuracy (95.81%).
- 🎯 **Glioma recall gap.** Recall is 98.21% on validation but 84.00% on the test set, which suggests a distribution shift between the two splits.
- 🔁 **Shortcut learning.** Some errors focus on the skull or image borders, as shown by Grad-CAM.
- 🧬 **No patient-level split.** Patient identifiers are not available, so images from the same patient may appear in different splits.
- ⚖️ **Comparison is not isolated.** The two models differ in pretraining, learning-rate schedule, and training environment.
- 🏥 **Not a medical device.** Outputs must never be used for clinical decisions.

---

## 🔮 Future Work

- 🎯 Improve glioma recall with class-weighted loss or targeted augmentation
- 🧬 Use patient-level splitting to prevent leakage
- 🌍 Validate on external MRI datasets from other sources
- 🧠 Explore newer architectures such as EfficientNet for comparison
- 📏 Add uncertainty estimation beyond softmax confidence

---

## 👥 Team

| | Name | Profile |
|---|---|---|
| 👨‍💻 | **Abdalrahman Ebrahim Hassan** | [@Abdalrahman-Ebrahim](https://github.com/Abdalrahman-Ebrahim) |
| 👨‍💻 | **Mostafa Mohamed Atya** | [@mostafa-mohamed2004](https://github.com/mostafa-mohamed2004) |