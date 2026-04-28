"""
02_train.py - YOLO Training Entry Point
=======================================
Fine-tunes a free Ultralytics YOLO checkpoint on the indoor object dataset.

The script prefers the augmented training corpus when it exists. That keeps
the workflow simple:
  1. python 01_preprocess.py
  2. python 02_train.py
  3. python 05_evaluate.py

The resulting best.pt is copied to the project root for inference and the
dashboard.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from vision_pipeline import (
    AUGMENTED_DATA_DIR,
    BASE_MODEL_CANDIDATES,
    DATA_DIR,
    ENSEMBLE_MANIFEST_PATH,
    ARTIFACTS_DIR,
    MODEL_PATH,
    REPORTS_DIR,
    dataset_yaml_path,
    ensure_dir,
    load_json,
    save_json,
    summarize_dataset_counts,
)


def resolve_dataset_yaml() -> Path:
    augmented_yaml = dataset_yaml_path(AUGMENTED_DATA_DIR)
    if augmented_yaml.exists():
        return augmented_yaml
    return dataset_yaml_path(DATA_DIR)


def copy_best_weights(save_dir: Path, artifact_name: str | None = None) -> Path | None:
    candidate = save_dir / "weights" / "best.pt"
    if candidate.exists():
        ensure_dir(ARTIFACTS_DIR)
        target = ARTIFACTS_DIR / artifact_name if artifact_name else MODEL_PATH
        shutil.copy2(candidate, target)
        return target
    return None


def train_yolo_model(
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    workers: int,
    patience: int,
    base_model: str,
    run_name: str,
    artifact_name: str | None = None,
) -> dict[str, object]:
    data_yaml_path = resolve_dataset_yaml()
    if not data_yaml_path.exists():
        raise FileNotFoundError(
            f"Could not find {data_yaml_path}. Run 01_preprocess.py first."
        )

    counts = summarize_dataset_counts(data_yaml_path.parent)
    print(f"Training data summary: train={counts.train}, valid={counts.valid}, test={counts.test}")
    print(f"Using dataset: {data_yaml_path}")
    print(f"Using base model: {base_model}")

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        patience=patience,
        project="robotic_vision_runs",
        name=run_name,
        exist_ok=True,
        plots=True,
        save=True,
    )

    trainer = getattr(model, "trainer", None)
    save_dir_value = getattr(trainer, "save_dir", None)
    if save_dir_value is None and hasattr(results, "save_dir"):
        save_dir_value = results.save_dir
    save_dir = Path(save_dir_value) if save_dir_value else Path.cwd()
    best_weights = copy_best_weights(save_dir, artifact_name=artifact_name)

    summary = {
        "dataset_yaml": str(data_yaml_path),
        "dataset_counts": {
            "train": counts.train,
            "valid": counts.valid,
            "test": counts.test,
            "total": counts.total,
        },
        "base_model": base_model,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "workers": workers,
        "patience": patience,
        "run_name": run_name,
        "save_dir": str(save_dir),
        "best_weights": str(best_weights) if best_weights else "",
    }

    ensure_dir(REPORTS_DIR)
    save_json(REPORTS_DIR / "training_summary.json", summary)
    save_json(REPORTS_DIR / f"training_summary_{run_name}.json", summary)

    print("\nTraining complete.")
    if best_weights:
        print(f"Best weights copied to {best_weights}")
    print(f"Training summary saved to {REPORTS_DIR / 'training_summary.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the indoor object detection model.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--device", type=str, default="cpu", help="Training device (cpu, 0, 1, ...).")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience.")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_CANDIDATES[0], help="Ultralytics base checkpoint to fine-tune.")
    parser.add_argument("--run-name", type=str, default="indoor_object_detector", help="Training run name.")
    parser.add_argument("--artifact-name", type=str, default="", help="Optional copied artifact name inside artifacts/.")
    parser.add_argument("--register-ensemble", action="store_true", help="Write the trained artifact into the ensemble manifest.")
    args = parser.parse_args()

    summary = train_yolo_model(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        base_model=args.base_model,
        run_name=args.run_name,
        artifact_name=args.artifact_name or None,
    )

    if args.register_ensemble and summary.get("best_weights"):
        existing = load_json(ENSEMBLE_MANIFEST_PATH, default={}) or {}
        weights = []
        for value in list(existing.get("weights", [])) + [summary["best_weights"]]:
            if value and value not in weights:
                weights.append(value)
        manifest = {
            "weights": weights,
            "primary": existing.get("primary", weights[0] if weights else summary["best_weights"]),
            "run_name": args.run_name,
        }
        save_json(ENSEMBLE_MANIFEST_PATH, manifest)
        print(f"Ensemble manifest updated at {ENSEMBLE_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
