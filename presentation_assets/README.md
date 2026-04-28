# Presentation Assets

This folder is the one-stop place for the demo and presentation materials.

## What is here

- `logs/detections.log` - live detection log written by the dashboard
- `reports/model_metrics.json` - current local model evaluation report
- `reports/model_metrics_yolov8n.json` - Colab-trained model evaluation report
- `reports/model_comparison.md` - human-readable comparison table
- `reports/model_comparison.json` - machine-readable comparison data
- `reports/model_report.md` - summary report for the current best model
- `reports/regression_check.json` - regression-test result
- `reports/regression_report.json` - detailed regression check output
- `reports/baseline_metrics.json` - baseline used for regression checking
- `reports/training_curves_local.png` - saved training-curve preview for the local model
- `reports/training_curves_yolov8n.png` - saved training-curve preview for the Colab model
- `training_curves.png` - root training graph image used in slides if needed

## What stays outside this folder

- `artifacts/best.pt` - local model weights
- `artifacts/yolov8n_best.pt` - Colab model weights
- `artifacts/ensemble_manifest.json` - ensemble model registry

Those files are kept in `artifacts/` because they are the actual runtime model files.

## Quick presentation order

1. Start with `reports/model_comparison.md`
2. Show `reports/model_metrics.json`
3. Show `reports/training_curves_local.png`
4. Mention `logs/detections.log`
5. Open the dashboard and demonstrate the live camera feed

