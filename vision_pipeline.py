from __future__ import annotations

import json
import os
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import torch


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
AUGMENTED_DATA_DIR = ROOT_DIR / "data_augmented"
REPORTS_DIR = ROOT_DIR / "reports"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
LOGS_DIR = ROOT_DIR / "logs"
ROOT_MODEL_DIR = ROOT_DIR / "best.pt"
MODEL_PATH = ARTIFACTS_DIR / "best.pt"
ENSEMBLE_MANIFEST_PATH = ARTIFACTS_DIR / "ensemble_manifest.json"
MODEL_SELECTION_PATH = ARTIFACTS_DIR / "selected_model.json"
DETECTION_LOG_PATH = LOGS_DIR / "detections.log"
TRAINING_RUNS_DIR = ARTIFACTS_DIR / "training_runs"
BASE_MODEL_CANDIDATES = ("yolov8s.pt", "yolov8n.pt")
TARGET_TRAIN_IMAGES = 20000
ROLLING_LOG_LIMIT = 30
TELEMETRY_WINDOW = 8

# Regression guard thresholds are intentionally modest: they are meant to catch
# accidental quality drops, not reject every natural training fluctuation.
REGRESSION_THRESHOLDS = {
    "precision": 0.02,
    "recall": 0.02,
    "map50": 0.02,
    "map50_95": 0.02,
    "fitness": 0.02,
}


@dataclass(frozen=True)
class DatasetCounts:
    train: int = 0
    valid: int = 0
    test: int = 0

    @property
    def total(self) -> int:
        return self.train + self.valid + self.test


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_kaggle_auth_dir() -> Path | None:
    candidates = [
        Path.home() / ".kaggle",
        Path(os.environ.get("USERPROFILE", "")) / ".kaggle",
        Path("C:/msys64/home") / os.environ.get("USERNAME", "") / ".kaggle",
    ]
    for candidate in candidates:
        if candidate.exists() and any((candidate / name).exists() for name in ("access_token", "kaggle.json")):
            return candidate
    return None


def prepare_kaggle_env() -> dict[str, str]:
    env = os.environ.copy()
    auth_dir = find_kaggle_auth_dir()
    if auth_dir is None:
        return env

    access_token = auth_dir / "access_token"
    kaggle_json = auth_dir / "kaggle.json"
    if access_token.exists():
        env["KAGGLE_API_TOKEN"] = access_token.read_text(encoding="utf-8").strip()
    if kaggle_json.exists():
        env["KAGGLE_CONFIG_DIR"] = str(auth_dir)
    else:
        env["KAGGLE_CONFIG_DIR"] = str(auth_dir)
    return env


def ensure_model_file() -> Path:
    ensure_dir(ARTIFACTS_DIR)
    if MODEL_PATH.exists():
        return MODEL_PATH

    if ROOT_MODEL_DIR.is_file():
        shutil.copy2(ROOT_MODEL_DIR, MODEL_PATH)
        return MODEL_PATH

    if ROOT_MODEL_DIR.is_dir():
        archive_root = ROOT_MODEL_DIR / "best"
        if archive_root.exists() and archive_root.is_dir():
            with zipfile.ZipFile(MODEL_PATH, "w", compression=zipfile.ZIP_STORED) as archive:
                for file in archive_root.rglob("*"):
                    if file.is_file():
                        archive.write(file, arcname=str(Path("best") / file.relative_to(archive_root)))
            return MODEL_PATH

    return MODEL_PATH


def resolve_model_weights(model_id: str | None = None) -> list[Path]:
    option = get_model_option(model_id or load_selected_model_id())
    if option:
        weights = [Path(entry) for entry in option.get("weights", []) if Path(entry).exists()]
        if weights:
            return weights

    model_file = ensure_model_file()
    if model_file.exists():
        return [model_file]

    if ROOT_MODEL_DIR.exists() and ROOT_MODEL_DIR.is_file():
        return [ROOT_MODEL_DIR]

    return [Path(BASE_MODEL_CANDIDATES[0])]


def load_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def append_detection_log(entry: dict[str, Any]) -> None:
    ensure_dir(LOGS_DIR)
    line = json.dumps(entry, sort_keys=True)
    with DETECTION_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _quality_summary(quality: dict[str, Any] | None) -> str:
    quality = quality or {}
    parts: list[str] = []
    for key, label in (
        ("precision", "P"),
        ("recall", "R"),
        ("map50", "mAP50"),
        ("map50_95", "mAP50-95"),
    ):
        value = quality.get(key)
        if value is not None:
            parts.append(f"{label} {float(value):.3f}")
    return " | ".join(parts) if parts else "no metrics"


def _load_report_quality(report_path: Path) -> dict[str, Any]:
    report = load_json(report_path, default={}) or {}
    if isinstance(report, dict):
        quality = report.get("quality", {})
        if isinstance(quality, dict):
            return quality
    return {}


def available_model_options() -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = []

    local_report = REPORTS_DIR / "model_metrics.json"
    local_quality = _load_report_quality(local_report) if local_report.exists() else {}
    if MODEL_PATH.exists():
        options.append(
            {
                "id": "local_best",
                "label": "Local best.pt" + (f" ({_quality_summary(local_quality)})" if local_quality else ""),
                "weights": [str(MODEL_PATH)],
                "report": str(local_report),
                "quality": local_quality,
                "preferred": bool(local_quality),
                "kind": "single",
            }
        )

    colab_report = REPORTS_DIR / "model_metrics_yolov8n.json"
    colab_quality = _load_report_quality(colab_report) if colab_report.exists() else {}
    colab_model = ARTIFACTS_DIR / "yolov8n_best.pt"
    if colab_model.exists():
        options.append(
            {
                "id": "colab_yolov8n",
                "label": "Colab yolov8n_best.pt" + (f" ({_quality_summary(colab_quality)})" if colab_quality else ""),
                "weights": [str(colab_model)],
                "report": str(colab_report),
                "quality": colab_quality,
                "preferred": False,
                "kind": "single",
            }
        )

    old_colab_model = ARTIFACTS_DIR / "yolov8n_best_old.pt"
    if old_colab_model.exists():
        options.append(
            {
                "id": "colab_yolov8n_old",
                "label": "Colab yolov8n_best_old.pt",
                "weights": [str(old_colab_model)],
                "report": str(colab_report),
                "quality": colab_quality,
                "preferred": False,
                "kind": "single",
            }
        )

    ensemble_weights = [str(path) for path in (MODEL_PATH, colab_model) if path.exists()]
    if len(ensemble_weights) >= 2:
        options.append(
            {
                "id": "ensemble_local_colab",
                "label": "Ensemble (not benchmarked)",
                "weights": ensemble_weights,
                "report": "",
                "quality": {},
                "preferred": False,
                "kind": "ensemble",
            }
        )

    return options


def get_model_option(model_id: str | None) -> dict[str, Any] | None:
    options = available_model_options()
    if not options:
        return None
    if model_id:
        for option in options:
            if option["id"] == model_id:
                return option
    preferred = next((option for option in options if option.get("preferred")), None)
    return preferred or options[0]


def load_selected_model_id() -> str | None:
    payload = load_json(MODEL_SELECTION_PATH, default=None)
    if isinstance(payload, dict):
        model_id = payload.get("model_id")
        if isinstance(model_id, str):
            return model_id
    option = get_model_option(None)
    return option["id"] if option else None


def save_selected_model_id(model_id: str) -> None:
    save_json(MODEL_SELECTION_PATH, {"model_id": model_id})


def dataset_image_count(split_dir: Path) -> int:
    if not split_dir.exists():
        return 0
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sum(1 for file in split_dir.iterdir() if file.is_file() and file.suffix.lower() in exts)


def summarize_dataset_counts(data_dir: Path | str = DATA_DIR) -> DatasetCounts:
    data_dir = Path(data_dir)
    train = dataset_image_count(data_dir / "train" / "images")
    valid = dataset_image_count(data_dir / "valid" / "images")
    test = dataset_image_count(data_dir / "test" / "images")
    return DatasetCounts(train=train, valid=valid, test=test)


def dataset_yaml_path(data_dir: Path | str = DATA_DIR) -> Path:
    return Path(data_dir) / "data.yaml"


def find_latest_results_csv() -> Path | None:
    candidates = []
    for base in (TRAINING_RUNS_DIR, ROOT_DIR / "runs"):
        if base.exists():
            candidates.extend(base.rglob("results.csv"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_training_history() -> dict[str, Any]:
    results_csv = find_latest_results_csv()
    if results_csv is None:
        return {
            "available": False,
            "source": "",
            "epochs": [],
            "train_box_loss": [],
            "train_cls_loss": [],
            "train_dfl_loss": [],
            "val_box_loss": [],
            "val_cls_loss": [],
            "val_dfl_loss": [],
            "precision": [],
            "recall": [],
            "map50": [],
            "map50_95": [],
        }

    df = pd.read_csv(results_csv)
    epoch_column = None
    for candidate in ("epoch", "epochs"):
        if candidate in df.columns:
            epoch_column = candidate
            break
    epochs = df[epoch_column].tolist() if epoch_column else list(range(len(df)))

    def column(*names: str) -> list[float]:
        for name in names:
            if name in df.columns:
                return [float(value) if pd.notna(value) else 0.0 for value in df[name].tolist()]
        return [0.0 for _ in epochs]

    return {
        "available": True,
        "source": str(results_csv),
        "epochs": [int(value) for value in epochs],
        "train_box_loss": column("train/box_loss", "train_box_loss"),
        "train_cls_loss": column("train/cls_loss", "train_cls_loss"),
        "train_dfl_loss": column("train/dfl_loss", "train_dfl_loss"),
        "val_box_loss": column("val/box_loss", "val_box_loss"),
        "val_cls_loss": column("val/cls_loss", "val_cls_loss"),
        "val_dfl_loss": column("val/dfl_loss", "val_dfl_loss"),
        "precision": column("metrics/precision(B)", "precision"),
        "recall": column("metrics/recall(B)", "recall"),
        "map50": column("metrics/mAP50(B)", "mAP50"),
        "map50_95": column("metrics/mAP50-95(B)", "mAP50-95"),
        "fitness": column("fitness"),
    }


def _draw_label(frame, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    cv2.rectangle(frame, (x, y - 20), (x + max(150, len(text) * 10), y + 6), (15, 23, 42), -1)
    cv2.rectangle(frame, (x, y - 20), (x + max(150, len(text) * 10), y + 6), color, 1)
    cv2.putText(frame, text, (x + 6, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)


class EnsembleDetector:
    def __init__(self, weights: list[Path] | None = None) -> None:
        from ultralytics import YOLO

        self.weights = weights or resolve_model_weights()
        self.models = [YOLO(str(path)) for path in self.weights]
        self.names = self.models[0].names if self.models else {}

    @property
    def description(self) -> str:
        return " + ".join(path.name for path in self.weights)

    def predict(
        self,
        frame,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 100,
        *,
        show_labels: bool = True,
        show_boxes: bool = True,
    ):
        try:
            from torchvision.ops import nms as torchvision_nms
        except Exception:
            torchvision_nms = None

        all_boxes = []
        for model in self.models:
            results = model(frame, verbose=False, conf=conf, iou=iou, max_det=max_det)
            boxes = results[0].boxes
            if boxes is None:
                continue
            for box in boxes:
                score = float(box.conf[0])
                class_id = int(box.cls[0])
                xyxy = [float(value) for value in box.xyxy[0].tolist()]
                all_boxes.append(
                    {
                        "xyxy": xyxy,
                        "confidence_score": score,
                        "class_id": class_id,
                        "object": self.names.get(class_id, str(class_id)),
                    }
                )

        merged: list[dict[str, Any]] = []
        if all_boxes and torchvision_nms is not None:
            grouped: dict[int, list[dict[str, Any]]] = {}
            for box in all_boxes:
                grouped.setdefault(int(box["class_id"]), []).append(box)
            for class_id, items in grouped.items():
                boxes = torch.tensor([item["xyxy"] for item in items], dtype=torch.float32)
                scores = torch.tensor([item["confidence_score"] for item in items], dtype=torch.float32)
                keep = torchvision_nms(boxes, scores, 0.45)
                for idx in keep.tolist():
                    merged.append(items[idx])
        else:
            merged = all_boxes

        annotated = frame.copy()
        for idx, box in enumerate(sorted(merged, key=lambda item: item["confidence_score"], reverse=True)):
            x1, y1, x2, y2 = map(int, box["xyxy"])
            color = (59, 130, 246) if idx == 0 else (16, 185, 129)
            if show_boxes:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            if show_labels:
                label = f"{box['object']} {box['confidence_score'] * 100:.1f}%"
                _draw_label(annotated, label, x1, max(25, y1), color)

        return annotated, merged


def recommended_action_for_class(class_name: str) -> str:
    normalized = class_name.strip().lower()
    if "door" in normalized:
        return "close the door"
    if "tv" in normalized or "monitor" in normalized:
        return "monitor the screen"
    if normalized in {"laptop", "keyboard", "mouse"}:
        return "monitor the workstation"
    if normalized in {"bottle", "chair", "couch", "dining table", "pole"}:
        return "monitor the scene"
    return "monitor the object"


def build_decision_summary(class_name: str, confidence: float, threshold: float) -> str:
    action = recommended_action_for_class(class_name)
    return (
        f"Accepted because confidence {confidence:.2f} exceeded threshold {threshold:.2f}; "
        f"recommended action: {action}."
    )


def detection_event(
    timestamp: str,
    class_name: str,
    confidence: float,
    threshold: float,
    *,
    box: list[float] | None = None,
    class_id: int | None = None,
) -> dict[str, Any]:
    accepted = confidence >= threshold
    action = recommended_action_for_class(class_name)
    return {
        "timestamp": timestamp,
        "object": class_name,
        "class_id": class_id,
        "confidence_score": round(confidence, 4),
        "confidence": f"{confidence * 100:.1f}%",
        "threshold": round(threshold, 4),
        "accepted": accepted,
        "decision_summary": build_decision_summary(class_name, confidence, threshold),
        "recommended_action": action,
        "box": box or [],
    }


def format_metric(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def metric_snapshot(model_metrics: dict[str, Any] | None) -> dict[str, Any]:
    model_metrics = model_metrics or {}
    quality = model_metrics.get("quality") if isinstance(model_metrics.get("quality"), dict) else model_metrics
    return {
        "precision": float(quality.get("precision", 0.0)),
        "recall": float(quality.get("recall", 0.0)),
        "map50": float(quality.get("map50", 0.0)),
        "map50_95": float(quality.get("map50_95", 0.0)),
        "fitness": float(quality.get("fitness", 0.0)),
        "status": model_metrics.get("status", quality.get("status", "unavailable")),
        "source": model_metrics.get("weights", quality.get("source", "not yet evaluated")),
        "generated_at": model_metrics.get("generated_at", quality.get("generated_at", "")),
    }


def compare_metrics(current: dict[str, float], baseline: dict[str, float], thresholds: dict[str, float] | None = None) -> list[dict[str, Any]]:
    thresholds = thresholds or REGRESSION_THRESHOLDS
    current_snapshot = metric_snapshot(current)
    baseline_snapshot = metric_snapshot(baseline)
    checks: list[dict[str, Any]] = []
    for key, tolerance in thresholds.items():
        current_value = float(current_snapshot.get(key, 0.0))
        baseline_value = float(baseline_snapshot.get(key, 0.0))
        delta = current_value - baseline_value
        checks.append(
            {
                "metric": key,
                "baseline": baseline_value,
                "current": current_value,
                "delta": delta,
                "threshold": tolerance,
                "passed": delta >= -tolerance,
            }
        )
    return checks


def regression_status(checks: list[dict[str, Any]]) -> dict[str, Any]:
    passed = all(check["passed"] for check in checks) if checks else True
    return {
        "passed": passed,
        "failed_metrics": [check["metric"] for check in checks if not check["passed"]],
    }
