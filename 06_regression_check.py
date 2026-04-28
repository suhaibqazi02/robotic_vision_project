"""
06_regression_check.py - Regression Guard for Model Quality
============================================================
This script compares the latest evaluation report against the baseline
snapshot and exits with a non-zero code if quality regresses.

Use it after training or in CI:
    python 05_evaluate.py
    python 06_regression_check.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

from vision_pipeline import (
    REPORTS_DIR,
    compare_metrics,
    load_json,
    metric_snapshot,
    regression_status,
    save_json,
)


def load_current_report() -> dict[str, object]:
    report_path = REPORTS_DIR / "model_metrics.json"
    report = load_json(report_path, default=None)
    if report is None:
        raise FileNotFoundError("No model_metrics.json found. Run 05_evaluate.py first.")
    return report


def run_regression_check(strict: bool = True) -> dict[str, object]:
    report = load_current_report()
    current_quality = metric_snapshot(report)

    baseline_path = REPORTS_DIR / "baseline_metrics.json"
    baseline = load_json(baseline_path, default=None)
    if baseline is None:
        if strict:
            raise FileNotFoundError("No baseline_metrics.json found. Run 05_evaluate.py first.")
        baseline = current_quality
        save_json(baseline_path, baseline)

    checks = compare_metrics(current=current_quality, baseline=baseline)
    regression = regression_status(checks)
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": regression["passed"],
        "failed_metrics": regression["failed_metrics"],
        "checks": checks,
        "current": current_quality,
        "baseline": baseline,
    }
    save_json(REPORTS_DIR / "regression_check.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a regression check against the baseline metrics.")
    parser.add_argument("--allow-bootstrap", action="store_true", help="Create a baseline if one does not exist.")
    args = parser.parse_args()

    try:
        result = run_regression_check(strict=not args.allow_bootstrap)
    except Exception as exc:
        print(str(exc))
        sys.exit(1)

    print(f"Regression passed: {result['passed']}")
    if result["failed_metrics"]:
        print("Failed metrics:", ", ".join(result["failed_metrics"]))
        sys.exit(1)


if __name__ == "__main__":
    main()

