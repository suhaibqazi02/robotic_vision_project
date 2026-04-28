"""
01_preprocess.py - Dataset Acquisition, Path Patching, and Augmentation
========================================================================
This script prepares the indoor-object-detection dataset for local use.

It performs three jobs:
  1. Download and extract the Kaggle dataset if it is not already present.
  2. Patch data.yaml so YOLO points to local Windows paths.
  3. Expand the training split with safe augmentations until the corpus
     reaches the requested size target.

The augmentation step only touches the training images. Validation and test
data are copied as-is so model evaluation remains honest.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from vision_pipeline import (
    AUGMENTED_DATA_DIR,
    DATA_DIR,
    TARGET_TRAIN_IMAGES,
    dataset_image_count,
    dataset_yaml_path,
    ensure_dir,
    prepare_kaggle_env,
    save_json,
    summarize_dataset_counts,
)


def resolve_kaggle_command() -> str:
    kaggle_cmd = shutil.which("kaggle")
    if kaggle_cmd:
        return kaggle_cmd

    scripts_dir = Path(sys.executable).resolve().parent / "Scripts" / "kaggle.exe"
    if scripts_dir.exists():
        return str(scripts_dir)

    return "kaggle"


def download_and_extract_dataset(dataset_name: str = "thepbordin/indoor-object-detection", data_dir: Path = DATA_DIR) -> None:
    """
    Download the Kaggle dataset if it is missing. The script skips this step
    when a populated dataset already exists.
    """
    if data_dir.exists() and any(child.is_dir() for child in data_dir.iterdir()):
        print(f"Dataset directory '{data_dir}' already exists. Skipping download.")
        return

    ensure_dir(data_dir)
    kaggle_cmd = resolve_kaggle_command()
    print(f"Downloading dataset {dataset_name} to {data_dir}...")

    try:
        subprocess.run(
            [kaggle_cmd, "datasets", "download", "-d", dataset_name, "-p", str(data_dir)],
            check=True,
            env=prepare_kaggle_env(),
        )
    except FileNotFoundError:
        print("\nError: Could not find Python or the Kaggle CLI module.")
        print("Install it with: pip install kaggle")
        return
    except subprocess.CalledProcessError as exc:
        print(f"\nError: Kaggle command failed with status {exc.returncode}.")
        print("Make sure kaggle.json is configured under your user profile.")
        return

    zip_filename = f"{dataset_name.split('/')[-1]}.zip"
    zip_file = data_dir / zip_filename
    if not zip_file.exists():
        print(f"Failed to find the downloaded zip file: {zip_file}")
        return

    print(f"Extracting {zip_filename}...")
    with zipfile.ZipFile(zip_file, "r") as zip_ref:
        zip_ref.extractall(data_dir)
    zip_file.unlink(missing_ok=True)
    print("Extraction complete.")


def patch_yaml_paths(yaml_path: Path) -> None:
    """
    Rewrite train/val/test paths in a YOLO data.yaml file to point to the
    local dataset directory.
    """
    if not yaml_path.exists():
        print(f"Warning: {yaml_path} not found.")
        return

    abs_dir = yaml_path.parent.resolve().as_posix()
    with yaml_path.open("r", encoding="utf-8") as fh:
        lines = fh.readlines()

    with yaml_path.open("w", encoding="utf-8") as fh:
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("train:"):
                fh.write(f"train: {abs_dir}/train/images\n")
            elif stripped.startswith("val:"):
                fh.write(f"val: {abs_dir}/valid/images\n")
            elif stripped.startswith("test:"):
                fh.write(f"test: {abs_dir}/test/images\n")
            else:
                fh.write(line)
    print(f"Patched YOLO paths in {yaml_path}")


def _list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in exts])


def _load_labels(label_path: Path) -> list[list[float]]:
    if not label_path.exists():
        return []
    labels: list[list[float]] = []
    with label_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            labels.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
    return labels


def _save_labels(label_path: Path, labels: list[list[float]]) -> None:
    ensure_dir(label_path.parent)
    with label_path.open("w", encoding="utf-8") as fh:
        for class_id, x_center, y_center, width, height in labels:
            fh.write(f"{int(class_id)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def _apply_photometric_augmentation(image: np.ndarray, rng: random.Random) -> np.ndarray:
    augmented = image.copy()

    brightness = 0.85 + rng.random() * 0.3
    contrast = 0.85 + rng.random() * 0.35
    augmented = cv2.convertScaleAbs(augmented, alpha=contrast, beta=(brightness - 1.0) * 40.0)

    if rng.random() < 0.5:
        hsv = cv2.cvtColor(augmented, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.85 + rng.random() * 0.3
        hsv[:, :, 2] *= 0.85 + rng.random() * 0.3
        hsv[:, :, 1:] = np.clip(hsv[:, :, 1:], 0, 255)
        augmented = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if rng.random() < 0.45:
        sigma = rng.uniform(2.0, 8.0)
        noise_seed = rng.randint(0, 10_000)
        noise_array = np.random.default_rng(noise_seed).normal(0, sigma, augmented.shape).astype(np.float32)
        augmented = np.clip(augmented.astype(np.float32) + noise_array, 0, 255).astype(np.uint8)

    if rng.random() < 0.35:
        kernel = 3 if rng.random() < 0.5 else 5
        augmented = cv2.GaussianBlur(augmented, (kernel, kernel), 0)

    return augmented


def _maybe_flip(image: np.ndarray, labels: list[list[float]], rng: random.Random) -> tuple[np.ndarray, list[list[float]]]:
    if rng.random() < 0.5:
        flipped = cv2.flip(image, 1)
        flipped_labels = []
        for class_id, x_center, y_center, width, height in labels:
            flipped_labels.append([class_id, 1.0 - x_center, y_center, width, height])
        return flipped, flipped_labels
    return image, labels


def _copy_split(src_split: Path, dst_split: Path) -> None:
    if not src_split.exists():
        return
    for folder in ("images", "labels"):
        src_folder = src_split / folder
        dst_folder = dst_split / folder
        ensure_dir(dst_folder)
        if not src_folder.exists():
            continue
        for file in src_folder.iterdir():
            if file.is_file():
                shutil.copy2(file, dst_folder / file.name)


def _repair_label_pairs(images_dir: Path, labels_dir: Path, source_labels_dir: Path) -> int:
    repaired = 0
    for image_path in _list_images(images_dir):
        label_name = f"{image_path.stem}.txt"
        label_path = labels_dir / label_name
        if label_path.exists():
            continue

        base_stem = image_path.stem.split("_aug", 1)[0]
        source_label = source_labels_dir / f"{base_stem}.txt"
        if "_aug" not in image_path.stem and source_label.exists():
            shutil.copy2(source_label, label_path)
        else:
            label_path.write_text("", encoding="utf-8")
        repaired += 1
    return repaired


def build_augmented_dataset(source_dir: Path = DATA_DIR, target_train_images: int = TARGET_TRAIN_IMAGES, seed: int = 7) -> Path:
    """
    Create a larger training corpus using safe augmentations.
    The generated dataset lives in data_augmented/.
    """
    source_dir = Path(source_dir)
    augmented_dir = AUGMENTED_DATA_DIR
    manifest_path = augmented_dir / "augmentation_manifest.json"

    counts = summarize_dataset_counts(source_dir)
    if counts.train == 0:
        raise FileNotFoundError("Training split not found. Run the Kaggle download first.")

    if augmented_dir.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("total_train_images", 0) >= target_train_images:
            print(f"Augmented dataset already exists at {augmented_dir}. Skipping regeneration.")
            return augmented_dir

    print(f"Building augmented training set to reach at least {target_train_images} training images...")
    ensure_dir(augmented_dir)

    # Copy validation and test splits unchanged.
    _copy_split(source_dir / "valid", augmented_dir / "valid")
    _copy_split(source_dir / "test", augmented_dir / "test")

    train_images = _list_images(source_dir / "train" / "images")
    train_labels_dir = source_dir / "train" / "labels"
    output_train_images = augmented_dir / "train" / "images"
    output_train_labels = augmented_dir / "train" / "labels"
    ensure_dir(output_train_images)
    ensure_dir(output_train_labels)

    current_train_images = len(_list_images(output_train_images))
    remaining_needed = max(0, target_train_images - current_train_images)
    if remaining_needed == 0:
        print(f"Augmented training set already has {current_train_images} images.")
    else:
        print(f"Current augmented count: {current_train_images}; need about {remaining_needed} more images.")

    rng = random.Random(seed)
    np.random.seed(seed)

    variants_per_image = max(1, math.ceil(remaining_needed / max(len(train_images), 1)))
    run_tag = int(time.time())
    generated = 0
    current_count = current_train_images

    for image_path in train_images:
        if current_count >= target_train_images:
            break

        label_path = train_labels_dir / f"{image_path.stem}.txt"
        labels = _load_labels(label_path)

        # Copy the original file into the augmented corpus.
        target_image = output_train_images / image_path.name
        target_label = output_train_labels / label_path.name
        if not target_image.exists():
            shutil.copy2(image_path, target_image)
            current_count += 1
        if label_path.exists() and not target_label.exists():
            shutil.copy2(label_path, target_label)

        for variant_idx in range(1, variants_per_image + 1):
            if current_count >= target_train_images:
                break
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            augmented = _apply_photometric_augmentation(image, rng)
            augmented, adjusted_labels = _maybe_flip(augmented, labels, rng)

            output_name = f"{image_path.stem}_aug{run_tag}_{variant_idx:02d}.jpg"
            label_name = f"{image_path.stem}_aug{run_tag}_{variant_idx:02d}.txt"
            cv2.imwrite(str(output_train_images / output_name), augmented)
            _save_labels(output_train_labels / label_name, adjusted_labels)
            generated += 1
            current_count += 1

    repaired = _repair_label_pairs(output_train_images, output_train_labels, train_labels_dir)

    # Refresh the YOLO config inside the generated dataset.
    source_yaml = source_dir / "data.yaml"
    destination_yaml = augmented_dir / "data.yaml"
    shutil.copy2(source_yaml, destination_yaml)
    patch_yaml_paths(destination_yaml)

    manifest = {
        "source_dataset": str(source_dir),
        "augmented_dataset": str(augmented_dir),
        "target_train_images": target_train_images,
        "original_train_images": len(train_images),
        "generated_augmented_images": generated,
        "repaired_label_pairs": repaired,
        "total_train_images": len(_list_images(output_train_images)),
        "validation_images": len(_list_images(augmented_dir / "valid" / "images")),
        "test_images": len(_list_images(augmented_dir / "test" / "images")),
    }
    save_json(manifest_path, manifest)
    print(f"Augmented dataset written to {augmented_dir}")
    print(f"Manifest saved to {manifest_path}")
    return augmented_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, patch, and augment the indoor object dataset.")
    parser.add_argument("--target-train-images", type=int, default=TARGET_TRAIN_IMAGES, help="Minimum size for the training split.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for dataset augmentation.")
    args = parser.parse_args()

    download_and_extract_dataset()
    patch_yaml_paths(dataset_yaml_path(DATA_DIR))

    counts = summarize_dataset_counts(DATA_DIR)
    print(f"Dataset counts before augmentation: train={counts.train}, valid={counts.valid}, test={counts.test}, total={counts.total}")

    if counts.train < args.target_train_images:
        build_augmented_dataset(DATA_DIR, target_train_images=args.target_train_images, seed=args.seed)
    else:
        print("Training split already meets the requested size target. Augmentation skipped.")


if __name__ == "__main__":
    main()
