# AI-Based E-Commerce Product Recognition System

An end-to-end deep learning and full-stack web application that classifies e-commerce product images into standardized retail categories. Built with **MobileNetV2** transfer learning (TensorFlow/Keras), a validated **FastAPI** inference service, and an interactive **Streamlit** frontend.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B)

---

## Overview & Key Features

Manual product tagging during catalog onboarding is slow and prone to taxonomy inconsistencies. This application automates product categorization while enforcing production software engineering standards:

* **Two-Stage Transfer Learning:** Uses a pretrained **MobileNetV2** backbone trained via initial classification-head feature extraction followed by selective top-30 layer fine-tuning.
* **Consistent Train/Serve Preprocessing:** Shares a single validation and normalization pipeline (`src/preprocessing.py`) between offline training and live API inference.
* **Decoupled REST API:** Exposes `POST /api/v1/predict` and `GET /health` via FastAPI with strict MIME-type checks, file-size limits (5 MB), and Pydantic response schemas.
* **Human-in-the-Loop Guardrail:** Flags predictions with confidence below `0.50` (`"needs_manual_review": true`) so catalog managers can verify uncertain items.
* **Interactive Web Interface:** Streamlit UI supporting drag-and-drop uploads, image previews, Top-3 probability bars, and inference latency metrics.

---

## System Architecture

1. **Frontend Client (`frontend/app.py`):** Accepts `JPEG`, `PNG`, or `WEBP` uploads and sends `multipart/form-data` requests to the backend.
2. **API Gateway & Validation (`api/main.py`):** Validates content type and payload size, decodes image bytes into `224 × 224 × 3` normalized tensors, and runs inference against the in-memory model loaded at startup via FastAPI's `lifespan` hook.
3. **Inference Engine (`models/product_classifier.keras`):** Outputs softmax probabilities across 10 retail classes, returning the Top-3 ranked categories, confidence scores, manual-review flag, and latency in milliseconds.

---

## Model Performance & Evaluation

Evaluated on an independent, held-out test set of **300 images** (30 samples per class across 10 balanced Fashion-MNIST categories):

| Metric | Score |
| :--- | :---: |
| **Test Top-1 Accuracy** | **83.33%** |
| **Test Macro Precision** | **0.8414** |
| **Test Macro Recall** | **0.8333** |
| **Test Macro F1-Score** | **0.8342** |
| **Validation Top-3 Accuracy** | **98.67%** |

* **Top-Performing Classes:** `Bag` (1.0000 F1), `Trouser` (0.9492 F1), `Sandal` (0.9310 F1), `T-shirt_top` (0.8966 F1), and `Ankle_boot` (0.8929 F1).
* **Primary Error Pattern:** Visual silhouette overlap between long-sleeved upper garments (`Coat`, `Pullover`, and `Shirt`) due to grayscale low-resolution source images.
* **Evaluation Artifacts:** Normalized confusion matrix saved at `models/confusion_matrix.png`.

---

## Repository Structure

```text
ai-ecommerce-product-recognition/
├── api/
│   ├── __init__.py
│   ├── main.py                  # FastAPI application (/health, /api/v1/predict)
│   └── schemas.py               # Pydantic request/response models
├── frontend/
│   └── app.py                   # Streamlit web interface
├── models/
│   ├── product_classifier.keras # Trained MobileNetV2 model weights
│   ├── labels.json              # Ordered class index mapping
│   └── confusion_matrix.png     # Normalized test-set confusion matrix
├── src/
│   ├── __init__.py
│   ├── prepare_quick_data.py    # Exports Fashion-MNIST into train/val/test folders
│   ├── preprocessing.py         # Shared image decoding, resizing, and normalization
│   ├── train.py                 # Two-stage MobileNetV2 training & export script
│   └── evaluate.py              # Test-set metrics & confusion matrix generator
├── tests/
│   └── test_api.py              # Pytest suite for valid and edge-case API inputs
├── requirements.txt
└── README.md
