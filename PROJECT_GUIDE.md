# Robotic Vision Project Guide

This document explains the project end-to-end: what it does, what it does not do, how the workflow is organized, and how to run the system from scratch.

## 1. What This Project Is

This is a real-time indoor object detection system for a basic robotic vision demo. It uses:

- a webcam as the live sensor
- YOLO object detection for inference
- a Flask dashboard for live telemetry and diagnostics
- model evaluation reports for precision, recall, and mAP
- regression checks to catch accidental quality drops

The system is focused on indoor object detection, not generic natural-language AI.

## 2. What This Project Is Not

It is not:

- a hot/cold classifier
- a chatbot
- a segmentation system
- a face recognition system
- a production robotics controller

The current model predicts object classes and bounding boxes, then the dashboard turns those predictions into human-readable actions such as "close the door" when an opened door is detected.

## 3. Branch Workflow

The repo now uses three main branches:

- `main`: stable reference branch
- `development`: active feature and model-work branch
- `staging`: pre-demo / pre-submission validation branch

Suggested flow:

1. Work on `development`.
2. Run preprocessing, training, evaluation, and regression checks.
3. Merge or copy the ready state into `staging` for final verification.
4. Promote to `main` only when the build is ready to submit or demo.

## 4. Repository Files

- `01_preprocess.py`
  - downloads the Kaggle dataset
  - patches the YAML paths for local use
  - creates an augmented training corpus if the original training set is smaller than the target size

- `02_train.py`
  - fine-tunes a YOLO model
  - prefers the augmented dataset when available
  - copies the resulting `best.pt` to the repository root

- `03_inference.py`
  - runs webcam inference in a plain OpenCV window
  - shows the detected class, confidence, and suggested action

- `04_dashboard.py`
  - serves the Flask app
  - streams webcam video
  - exposes telemetry and diagnostics APIs
  - publishes evaluation metrics and regression status

- `05_evaluate.py`
  - runs validation on the `val` or `test` split
  - writes `reports/model_metrics.json`
  - writes `reports/model_report.md`
  - creates or refreshes the baseline metrics snapshot when asked

- `06_regression_check.py`
  - compares the latest metrics report to the baseline
  - exits non-zero if precision, recall, or mAP drift beyond tolerance

- `tests/test_regression_logic.py`
  - unit tests for the helper logic behind actions and regression checks

- `vision_pipeline.py`
  - shared utilities for paths, metrics, actions, and regression comparisons

## 5. Dataset Strategy

The project uses the Kaggle indoor object detection dataset:

- source: `thepbordin/indoor-object-detection`
- format: YOLO object detection labels
- purpose: indoor object detection

The raw dataset is relatively small, so the project automatically expands the training split with safe augmentations until the training corpus reaches the target size of 20,000 images or more.

The augmentation strategy keeps validation and test data untouched so evaluation stays honest.

## 6. Model Choice

The project now prefers a stronger free YOLO base checkpoint for training and inference fallback:

- `best.pt` if a trained model exists
- `yolov8s.pt` as the default free base model
- `yolov8n.pt` is still a lightweight fallback if needed in an offline or constrained environment

Why this choice:

- YOLO is fast enough for live webcam use
- the free Ultralytics weights can be trained without paid tooling
- `yolov8s` gives a better quality/speed balance than the nano baseline

## 7. Google Colab Training

If you do not want to train locally, use the Colab workflow:

- [`COLAB_TRAINING.ipynb`](COLAB_TRAINING.ipynb) for a ready-to-run notebook
- [`COLAB_WORKFLOW.md`](COLAB_WORKFLOW.md) for the command-by-command version

This path:

- downloads and prepares the dataset
- expands the training split to 20k+ images
- trains the YOLO models on GPU
- saves `results.csv` so the dashboard can plot training-loss graphs

## 8. Evaluation Metrics

For object detection, "accuracy" is not the main metric. The project reports:

- precision
- recall
- mAP50
- mAP50-95
- fitness

These values are written into the evaluation report and displayed in the dashboard.

## 9. Regression Testing

The project now includes regression testing in two layers:

1. Metric regression
   - `05_evaluate.py` saves the latest metrics
   - `06_regression_check.py` compares them against the baseline snapshot
   - the check fails if the new model drops too far below the baseline

2. Unit regression
   - `tests/test_regression_logic.py` verifies the action mapping and comparison logic

This is more robust than simple "it runs" testing, because it tracks whether the model quality is getting worse.

## 10. Model Comparison

Use `python 07_compare_models.py` to generate a model comparison report. It ranks the available trained models by detection quality so you can quickly see which one is strongest for the demo.

## 11. Explainability and Logs

The dashboard does not expose hidden chain-of-thought. Instead, it shows a safe, human-readable decision summary:

- detected class
- confidence score
- threshold used
- recommended action
- short explanation of why the detection was accepted

Example:

- class: `Opened Door`
- confidence: `91.2%`
- action: `close the door`
- summary: accepted because confidence exceeded the threshold

That gives you transparency without pretending to expose internal model reasoning.

## 12. What The Dashboard Shows

The dashboard includes:

- live video feed
- detection log
- model selector for local best, Colab best, and ensemble mode
- CPU usage
- RAM usage
- inference latency
- FPS
- API latency
- detection class distribution
- model quality snapshot
- regression status

## 13. How To Run It

Install dependencies:

```powershell
pip install -r requirements.txt
```

Download and prepare the dataset:

```powershell
python 01_preprocess.py
```

Train the model:

```powershell
python 02_train.py
```

Evaluate the model:

```powershell
python 05_evaluate.py
```

Run the regression check:

```powershell
python 06_regression_check.py
```

Launch the dashboard:

```powershell
python 04_dashboard.py
```

Optional standalone webcam demo:

```powershell
python 03_inference.py
```

## 14. Recommended Demo Flow

For a university evaluation, the safest sequence is:

1. `python 01_preprocess.py`
2. `python 02_train.py`
3. `python 05_evaluate.py`
4. `python 06_regression_check.py`
5. `python 04_dashboard.py`

If `06_regression_check.py` passes, you have a defendable model-quality story.

## 13. Output Artifacts

The important generated files are:

- `best.pt`
- `reports/training_summary.json`
- `reports/model_metrics.json`
- `reports/model_report.md`
- `reports/baseline_metrics.json`
- `reports/regression_report.json`
- `reports/regression_check.json`
- `data_augmented/`

## 14. Notes For Presentation

When you present this project, emphasize:

- it is a detection system, not a classifier for hot/cold
- the dataset was expanded with augmentation to meet the 20k target
- evaluation is based on detection metrics, not generic accuracy
- regression checks protect against quality drops
- the dashboard gives both operational telemetry and model-quality data

## 15. Limitations

- Webcam access is required for live demo mode
- CPU-only training is slower than GPU training
- the dashboard is designed for indoor object detection classes from the dataset
- the action hints are rule-based explanations on top of detection outputs, not a separate reasoning model
