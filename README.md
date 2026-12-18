<h1 align="center">🧠 Brain Tumor MRI Classification</h1>

<p align="center">
  An end-to-end computer vision application that classifies brain MRI scans<br>
  into four classes, with Grad-CAM explanations and a Streamlit web interface.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C" alt="PyTorch">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B" alt="Streamlit">
  <img src="https://img.shields.io/badge/Test%20Accuracy-95.81%25-brightgreen" alt="Test accuracy">
</p>

> ⚠️ **Disclaimer:** This project is for education and research only. It is **not a medical device** and must not be used for clinical diagnosis.

---

## ✨ Features

- 📤 **Upload** a brain MRI image (PNG, JPG, JPEG)
- 🎯 **Predict** one of four tumor classes with a confidence score
- 🔥 **Explain** each prediction with a Grad-CAM heatmap
- 📊 **Compare** the baseline CNN and ResNet18 on the same test set
- 💾 **Download** the prediction (CSV) and the Grad-CAM image (PNG)

---

## 🖼️ Application Preview

### Before uploading an image

![Application home screen](docs/images/01_app_home.png)

### After prediction, with Grad-CAM explanation

![Prediction and Grad-CAM result](docs/images/02_app_prediction.png)

---

## 🧩 Tech Stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch, torchvision |
| Model | ResNet18 with ImageNet weights (transfer learning) |
| Explainability | Grad-CAM (custom implementation) |
| Evaluation | scikit-learn, pandas, NumPy |
| Visualization | Matplotlib |
| Web app | Streamlit |

---

## 📊 Results

Evaluated on the held-out test set (1600 images, never used for training or model selection).

| Model | Test Accuracy |
|---|---|
| Baseline CNN (trained from scratch) | 70.69% |
| **ResNet18 (transfer learning)** | **95.81%** |

### ResNet18 per-class performance

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| glioma | 1.0000 | 0.8400 | 0.9130 |
| meningioma | 0.8962 | 0.9925 | 0.9419 |
| notumor | 0.9592 | 1.0000 | 0.9792 |
| pituitary | 0.9901 | 1.0000 | 0.9950 |

---

## 🔍 Explainability

Grad-CAM heatmaps are generated for every prediction. For misclassified glioma cases, some heatmaps focus on the skull or image borders instead of the tumor. This indicates **shortcut learning**, where the model relies on visual patterns outside the lesion.

---

## 🗂️ Project Structure

```
brain-tumor-mri/
├── app/                  # Streamlit web application
├── data/
│   ├── raw/              # Dataset (not included, see setup)
│   └── processed/
├── docs/images/          # Screenshots for this README
├── models/               # Trained weights
├── notebooks/            # EDA, preprocessing, training, evaluation, Grad-CAM
├── reports/              # Figures and comparison results
├── src/
│   ├── data/             # Dataset loading and preprocessing
│   ├── explain/          # Grad-CAM
│   ├── models/           # CNN and ResNet18 definitions
│   └── training/         # Training and evaluation loops
├── requirements.txt
└── README.md
```

---

## 📦 Dataset

Download the dataset from Kaggle:
👉 [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

Extract it so the folder looks like this:

```
data/raw/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

---

## ⚙️ Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## ▶️ Run the App

```bash
streamlit run app/streamlit_app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`), then upload a brain MRI image.

---

## 📓 Notebooks

Run them in this order:

1. `01_eda.ipynb`: data integrity, image dimensions, and class distribution
2. `02_preprocessing.ipynb`: transforms and dataset splits
3. `03_baseline_cnn.ipynb`: baseline CNN training
4. `04_resnet_training.ipynb`: ResNet18 training (run on Google Colab GPU)
5. `05_evaluation.ipynb`: test-set evaluation and model comparison
6. `06_gradcam.ipynb`: Grad-CAM explanations

---

## ⚠️ Known Limitations

- **Single public dataset.** The model was trained and tested on one dataset. Performance on images from other scanners, hospitals, or protocols is unknown.
- **Validation is optimistic.** The validation split is a random subset of the training folder, so validation accuracy (98.81%) is higher than test accuracy (95.81%).
- **Glioma recall gap.** Glioma recall is 98.21% on validation but 84.00% on the test set. This large difference suggests a distribution shift between the two splits, not only a model weakness. Most missed glioma cases were predicted as meningioma or notumor.
- **Shortcut learning.** Some misclassified cases attend to the skull or image borders, as shown by Grad-CAM.
- **No patient-level split.** Patient identifiers are not available in the dataset, so images from the same patient may appear in different splits.
- **Comparison is not isolated.** The CNN and ResNet18 differ in pretraining, learning-rate schedule, and training environment. The comparison shows the full ResNet18 setup performs better, not a single factor.
- **Not a medical device.** Outputs must never be used for clinical decisions.

**Future work:** targeted glioma improvement through class-weighted loss or targeted augmentation, patient-level splitting, and external validation on other datasets.

---

## 👤 Author

**Abdalrahman Ebrahim Hassan**
GitHub: [@Abdalrahman-Ebrahim](https://github.com/Abdalrahman-Ebrahim)