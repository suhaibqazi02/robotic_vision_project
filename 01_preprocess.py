"""
01_preprocess.py — Dataset Acquisition & Configuration Engine
=============================================================
This script is responsible for two critical operations:
  1. Downloading the 'indoor-object-detection' dataset from Kaggle via the CLI.
  2. Patching the dataset's data.yaml configuration file so that all directory
     paths point to the correct local Windows filesystem instead of the
     hardcoded Linux/Cloud paths that Kaggle ships by default.

Usage:
    python 01_preprocess.py

Prerequisites:
    - 'kaggle' pip package installed
    - A valid kaggle.json API token placed in ~/.kaggle/
"""

import os
import zipfile
import subprocess


def download_and_extract_dataset(dataset_name="thepbordin/indoor-object-detection", data_dir="data"):
    """
    Downloads the specified Kaggle dataset and extracts it into data_dir.
    Skips the download entirely if the dataset directory already exists
    and contains at least one subdirectory (indicating prior extraction).
    """
    def is_dataset_ready(directory):
        if not os.path.exists(directory):
            return False
        subdirs = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
        return len(subdirs) > 0

    if not is_dataset_ready(data_dir):
        os.makedirs(data_dir, exist_ok=True)
        print(f"Downloading dataset {dataset_name} to {data_dir}...")
        try:
            import shutil
            import sys

            # Attempt to locate the kaggle executable across multiple fallback paths
            kaggle_cmd = shutil.which("kaggle")

            if not kaggle_cmd:
                appdata = os.environ.get('APPDATA', '')
                fallback_path = os.path.join(appdata, 'Roaming', 'Python',
                    f'Python{sys.version_info.major}{sys.version_info.minor}', 'Scripts', 'kaggle.exe')
                alternative_path = os.path.join(appdata, 'Python',
                    f'Python{sys.version_info.major}{sys.version_info.minor}', 'Scripts', 'kaggle.exe')

                if os.path.exists(fallback_path):
                    kaggle_cmd = fallback_path
                elif os.path.exists(alternative_path):
                    kaggle_cmd = alternative_path
                else:
                    py_dir = os.path.dirname(sys.executable)
                    script_path = os.path.join(py_dir, 'Scripts', 'kaggle.exe')
                    if os.path.exists(script_path):
                        kaggle_cmd = script_path
                    else:
                        kaggle_cmd = "kaggle"

            try:
                subprocess.run(
                    [kaggle_cmd, "datasets", "download", "-d", dataset_name, "-p", data_dir],
                    check=True, shell=(kaggle_cmd == "kaggle")
                )
            except FileNotFoundError:
                print("\nError: Could not find 'kaggle' executable.")
                print("Please close and reopen this terminal to refresh your PATH,")
                print("or install the Kaggle CLI with: pip install kaggle\n")
                return
            except subprocess.CalledProcessError as e:
                print(f"\nError: Kaggle command failed (Status {e.returncode}).")
                print("Ensure 'kaggle.json' is placed in your ~/.kaggle/ directory.\n")
                return

            # Extract the downloaded zip archive
            zip_filename = f"{dataset_name.split('/')[1]}.zip"
            zip_file = os.path.join(data_dir, zip_filename)

            if os.path.exists(zip_file):
                print(f"Extracting {zip_filename}...")
                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                    zip_ref.extractall(data_dir)
                os.remove(zip_file)
                print("Extraction complete.")
            else:
                print("Failed to find the downloaded zip file.")
        except Exception as e:
            print(f"Unexpected error: {e}")
            print("Alternatively, download the data manually into the 'data' directory.")
    else:
        print(f"Dataset directory '{data_dir}' already exists. Skipping download.")


def patch_yaml_paths(data_dir="data"):
    """
    Kaggle's data.yaml ships with absolute paths pointing to /content/data/...
    (the default Google Colab filesystem). This function overwrites those paths
    dynamically with os.path.abspath() so they point to your local machine.
    """
    yaml_path = os.path.join(data_dir, "data.yaml")
    if not os.path.exists(yaml_path):
        print(f"Warning: {yaml_path} not found. Ensure dataset downloaded correctly.")
        return

    abs_dir = os.path.abspath(data_dir).replace("\\", "/")

    with open(yaml_path, 'r') as f:
        lines = f.readlines()

    with open(yaml_path, 'w') as f:
        for line in lines:
            if line.startswith("train:"):
                f.write(f"train: {abs_dir}/train/images\n")
            elif line.startswith("val:"):
                f.write(f"val: {abs_dir}/valid/images\n")
            elif line.startswith("test:"):
                f.write(f"test: {abs_dir}/test/images\n")
            else:
                f.write(line)
    print(f"Successfully configured {yaml_path} for your local system.")


if __name__ == "__main__":
    download_and_extract_dataset()
    patch_yaml_paths()
