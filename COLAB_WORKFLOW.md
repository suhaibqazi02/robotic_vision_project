# Google Colab Workflow

Use this workflow when you want to train the new detector on GPU and keep your laptop free.

## What This Does

- downloads the Kaggle dataset in Colab
- expands the training split to 20k+ images
- trains two YOLO models
- registers both weights as an ensemble
- evaluates the primary model
- saves training curves and metrics for the dashboard

## 1. Start A New Colab Notebook

Set the runtime to GPU:

- `Runtime`
- `Change runtime type`
- choose `T4 GPU`

## 2. Install Dependencies

```python
!pip install ultralytics kaggle pandas opencv-python psutil flask torchvision
```

## 3. Authenticate Kaggle

If you have a `kaggle.json` file, upload it to Colab and run:

```python
import os
from pathlib import Path

kaggle_dir = Path.home() / ".kaggle"
kaggle_dir.mkdir(parents=True, exist_ok=True)

# If you uploaded kaggle.json to /content/:
!cp /content/kaggle.json ~/.kaggle/kaggle.json
!chmod 600 ~/.kaggle/kaggle.json
```

If you only have a token string, save it as `~/.kaggle/access_token` in the same way your MINGW prompt did.

## 4. Clone The Repo

```python
!git clone https://github.com/suhaibqazi02/robotic_vision_project.git
%cd robotic_vision_project
```

## 5. Download And Prepare Data

```python
!python 01_preprocess.py --target-train-images 20000
```

This creates the augmented training corpus and patches the YAML paths for Colab.

## 6. Train The Primary Model

Recommended primary model:

```python
!python 02_train.py --base-model yolov8s.pt --run-name colab_yolov8s --artifact-name yolov8s_best.pt --register-ensemble
```

## 7. Train The Ensemble Partner

Recommended second model:

```python
!python 02_train.py --base-model yolov8n.pt --run-name colab_yolov8n --artifact-name yolov8n_best.pt --register-ensemble
```

After this, the repo writes `artifacts/ensemble_manifest.json` with both weights.

## 8. Evaluate

```python
!python 05_evaluate.py --split test --weights artifacts/yolov8s_best.pt --update-baseline
!python 06_regression_check.py
```

## 9. Download The Important Outputs

Download these files back to your laptop:

- `artifacts/yolov8s_best.pt`
- `artifacts/yolov8n_best.pt`
- `artifacts/ensemble_manifest.json`
- `reports/model_metrics.json`
- `reports/model_report.md`
- `runs/detect/**/results.csv`

## 10. What The Dashboard Will Show

Once those files are copied back into the repo, the dashboard will show:

- live detections
- action recommendations
- precision/recall/mAP/fitness table
- regression status
- training loss curves
- validation loss curves
- metric curves across epochs

