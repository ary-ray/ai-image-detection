# TruthLens AI - AI-Generated Image Detection System

Graduation Project - University of Ha'il  
**Supervisor:** Meiad Aljrad  
**Team Members:** Nasra Ali, Aryam Hammad, Roya Fayez, Mashael Al johny, Raghad Abdulrahman

---

## Overview

**TruthLens AI** is a deep-learning-based forensic system designed to classify authentic photographs versus AI-generated images. The project benchmarks two Convolutional Neural Network (CNN) architectures (**EfficientNet-B0** and **ResNet-50**) and provides a full-stack React + Express web interface alongside a Python/PyTorch training, evaluation, and Flask inference pipeline.

---

## Repository Structure

```text
ai-image-detection/
├── src/                        # React + TypeScript + Tailwind CSS frontend
├── server/                     # Express backend services (preprocessing, model service, dataset stats)
├── server.ts                   # Main Node.js/Express + Vite server entry point
├── python_pipeline/            # PyTorch training, evaluation, and Flask inference scripts
│   ├── preprocess_dataset.py   # Perceptual dHash deduplication and dataset splitting
│   ├── train_efficientnet.py   # EfficientNet-B0 transfer-learning training script
│   ├── train_resnet.py         # ResNet-50 transfer-learning training script
│   ├── test_comparison.py      # Model comparison evaluation script
│   ├── external_test.py        # External out-of-distribution generalization test script
│   ├── external_test_results.csv
│   ├── flask_app.py            # Flask inference API
│   ├── schema.sql              # Relational database schema
│   └── requirements.txt        # Python dependencies
├── package.json
├── tsconfig.json
└── vite.config.ts
```

> **Note:** Trained model weight files (`*.pth`), `node_modules/`, and private personal test photos (`python_pipeline/Real/`) are excluded from the repository via `.gitignore`.

---

## Dataset & Split

- **Dataset:** `Rajarshi-Roy-research/Defactify_Image_Dataset` (`10,000` images total: `5,000` Real + `5,000` AI-Generated)
- **Deduplication:** Perceptual 64-bit `dHash` verification (`0` duplicates found)
- **Split (`SEED = 42`):**
  - **Training (72% / 7,200):** 3,598 Real + 3,602 AI-Generated
  - **Validation (8% / 800):** 405 Real + 395 AI-Generated
  - **Testing (20% / 2,000):** 997 Real + 1,003 AI-Generated

---

## Experimental Results (25 Epochs, Google Colab Tesla T4)

### 1. In-Distribution Test Set (2,000 Images)

| Model | Accuracy | Precision | Recall | F1-Score | Latency (ms) | Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | 94.35% | 93.37% | 95.51% | 94.43% | 1.22 ms | 4.01M |
| **ResNet-50** | 94.40% | 92.71% | 96.41% | 94.53% | 3.12 ms | 23.51M |

### 2. External Generalization Test (`external_test.py`)

Evaluated on **40 unseen real-world images** (20 Real + 20 AI-Generated) using EfficientNet-B0:
- **Real:** 13 / 20 correct (**65.00%**)
- **AI-Generated:** 13 / 20 correct (**65.00%**)
- **Overall Accuracy:** 26 / 40 correct (**65.00%**)

---

## Getting Started

### 1. Run the Web Application
```bash
npm install
npm run dev
```
The web application starts on `http://localhost:3000`.

### 2. Run the Python Pipeline
```bash
pip install -r python_pipeline/requirements.txt
python python_pipeline/external_test.py
```
To launch the Python Flask inference API:
```bash
python python_pipeline/flask_app.py
```
## Step 4 Evaluation & Model Status

- *Current Model & Evaluation Status:* Step 4 evaluation records, training logs, benchmark summary, and evaluation CSVs have been added, with an external test accuracy of *65%*.
- *Large Files (Google Drive):* Files exceeding GitHub's 25MB per-file upload limit are hosted on Google Drive (shared with Anyone with the link – Viewer): [Add Google Drive link here if applicable].
- *Assistance & AI Disclosure:* AI tools and assistant support were used to organize Step 4 tasks, resolve GitHub upload/pull request steps, and draft documentation; all submitted files and evaluation results were reviewed and verified.
