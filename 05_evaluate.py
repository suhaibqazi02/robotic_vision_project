"""
05_evaluate.py - Model Evaluation and Quality Report
====================================================
Runs YOLO validation on the test split and writes a structured report to
reports/model_metrics.json.

This is the main source of truth for:
  - precision
  - recall
  - mAP50
  - mAP50-95
  - fitness

The regression check script reuses the report to detect quality drops.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

from vision_pipeline import (
    AUGMENTED_DATA_DIR,
    BASE_MODEL_CANDIDATES,
    DATA_DIR,
    REPORTS_DIR,
    compare_metrics,
    dataset_yaml_path,
    ensure_dir,
    load_json,
    metric_snapshot,
    regression_status,
    save_json,
    resolve_model_weights,
)


def resolve_dataset_yaml() -> Path:
    augmented_yaml = dataset_yaml_path(AUGMENTED_DATA_DIR)
    if augmented_yaml.exists():
        return augmented_yaml
    return dataset_yaml_path(DATA_DIR)


def resolve_weights(override: str | None = None) -> str:
    if override:
        return override
    weights = resolve_model_weights()
    if weights:
        return str(weights[0])
    return BASE_MODEL_CANDIDATES[0]


def extract_metrics(results) -> dict[str, float]:
    results_dict = getattr(results, "results_dict", {}) or {}
    box = getattr(results, "box", None)

    def pick(*keys: str, default: float = 0.0) -> float:
        for key in keys:
            if key in results_dict:
                try:
                    return float(results_dict[key])
                except (TypeError, ValueError):
                    continue
        return default

    precision = pick("metrics/precision(B)", "precision", default=float(getattr(box, "mp", 0.0)))
    recall = pick("metrics/recall(B)", "recall", default=float(getattr(box, "mr", 0.0)))
    map50 = pick("metrics/mAP50(B)", "mAP50", default=float(getattr(box, "map50", 0.0)))
    map50_95 = pick("metrics/mAP50-95(B)", "mAP50-95", default=float(getattr(box, "map", 0.0)))
    fitness = pick("fitness", default=float(results_dict.get("fitness", 0.0)))

    return {
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50_95": map50_95,
        "fitness": fitness,
    }


def render_markdown_report(report: dict[str, object]) -> str:
    quality = report.get("quality", {})
    comparison = report.get("comparison", {})
    regression = report.get("regression", {})

    lines = [
        "# Robotic Vision Model Report",
        "",
        f"- Generated at: {report.get('generated_at', 'n/a')}",
        f"- Weights: {report.get('weights', 'n/a')}",
        f"- Dataset: {report.get('dataset_yaml', 'n/a')}",
        f"- Split: {report.get('split', 'n/a')}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Precision | {quality.get('precision', 0.0):.4f} |",
        f"| Recall | {quality.get('recall', 0.0):.4f} |",
        f"| mAP50 | {quality.get('map50', 0.0):.4f} |",
        f"| mAP50-95 | {quality.get('map50_95', 0.0):.4f} |",
        f"| Fitness | {quality.get('fitness', 0.0):.4f} |",
        "",
        "## Regression Summary",
        "",
        f"- Passed: {regression.get('passed', False)}",
        f"- Failed metrics: {', '.join(regression.get('failed_metrics', [])) or 'none'}",
        "",
        "| Metric | Baseline | Current | Delta |",
        "|---|---:|---:|---:|",
    ]

    for item in comparison.get("checks", []):
        lines.append(
            f"| {item['metric']} | {item['baseline']:.4f} | {item['current']:.4f} | {item['delta']:+.4f} |"
        )

    return "\n".join(lines)


def evaluate_model(split: str = "test", update_baseline: bool = False, weights_override: str | None = None) -> dict[str, object]:
    data_yaml_path = resolve_dataset_yaml()
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"Could not find {data_yaml_path}. Run 01_preprocess.py first.")

    ensure_dir(REPORTS_DIR)
    weights = resolve_weights(weights_override)
    print(f"Evaluating model weights -> {weights}")
    print(f"Using dataset -> {data_yaml_path} ({split} split)")

    model = YOLO(weights)
    results = model.val(
        data=str(data_yaml_path),
        split=split,
        plots=True,
        verbose=False,
        save_json=True,
    )

    quality = extract_metrics(results)
    current = metric_snapshot(quality)
    baseline_path = REPORTS_DIR / "baseline_metrics.json"
    baseline = load_json(baseline_path, default=None)

    if baseline is None or update_baseline:
        save_json(baseline_path, current)
        baseline = current

    comparison = {
        "checks": compare_metrics(
            current=quality,
            baseline=baseline,
        )
    }
    regression = regression_status(comparison["checks"])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "weights": weights,
        "dataset_yaml": str(data_yaml_path),
        "split": split,
        "quality": quality,
        "baseline": baseline,
        "comparison": comparison,
        "regression": regression,
        "status": "passed" if regression["passed"] else "failed",
    }

    save_json(REPORTS_DIR / "model_metrics.json", report)
    save_json(REPORTS_DIR / "regression_report.json", report)
    (REPORTS_DIR / "model_report.md").write_text(render_markdown_report(report), encoding="utf-8")

    print("\nModel quality summary:")
    for key, value in quality.items():
        print(f"  {key}: {value:.4f}")
    print(f"Regression passed: {regression['passed']}")
    if regression["failed_metrics"]:
        print("Failed metrics:", ", ".join(regression["failed_metrics"]))
    print(f"Report written to {REPORTS_DIR / 'model_metrics.json'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained model and generate a quality report.")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Dataset split to evaluate.")
    parser.add_argument("--update-baseline", action="store_true", help="Refresh the baseline metrics snapshot.")
    parser.add_argument("--weights", type=str, default="", help="Optional explicit weights path to evaluate.")
    args = parser.parse_args()

    evaluate_model(split=args.split, update_baseline=args.update_baseline, weights_override=args.weights or None)


if __name__ == "__main__":
    main()
