# Robotic Vision Project

Real-time indoor object detection for a university robotic vision demo.

## What It Does

- captures live webcam frames
- detects indoor objects with YOLO
- shows live telemetry and diagnostics in a Flask dashboard
- logs a human-readable decision summary for each detection
- generates model-quality reports and regression checks

## What It Is Not

- not a hot/cold classifier
- not a chatbot
- not a segmentation pipeline
- not a face-recognition system

## Branches

- `main` - stable branch
- `development` - active implementation branch
- `staging` - pre-demo / pre-submission validation branch

## Setup

```powershell
pip install -r requirements.txt
python 01_preprocess.py
python 02_train.py
python 05_evaluate.py
python 06_regression_check.py
python 04_dashboard.py
```

Optional standalone demo:

```powershell
python 03_inference.py
```

## Dataset Strategy

The repo uses the Kaggle indoor object detection dataset and automatically expands the training split with safe augmentations until it reaches 20k+ training images.

## Evaluation

The project reports:

- precision
- recall
- mAP50
- mAP50-95
- fitness

The latest metrics are shown in the dashboard and stored in `reports/`.

The dashboard also lets you switch between the local `best.pt`, the newer Colab `yolov8n_best.pt`, and an ensemble option when both are available.
Run `python 07_compare_models.py` to generate a side-by-side model comparison report.

## Regression Testing

Regression is now covered in two ways:

- `05_evaluate.py` creates the model-quality report
- `06_regression_check.py` compares it to the baseline and fails if quality drops too far
- `tests/test_regression_logic.py` covers the supporting logic

## Full Guide

See [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) for the complete explanation of the architecture, workflow, dataset plan, training process, dashboard, and evaluation strategy.
For the GPU training path, open [`COLAB_TRAINING.ipynb`](COLAB_TRAINING.ipynb) in Google Colab.
