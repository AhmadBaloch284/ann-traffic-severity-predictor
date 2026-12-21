"""Download and validate the Montgomery County Traffic Violations dataset."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests

DATASET_URL = (
    "https://data.montgomerycountymd.gov/api/views/4mse-ku6q/rows.csv?accessType=DOWNLOAD"
)
REQUIRED_TARGET_COLUMNS = [
    "Accident",
    "Property Damage",
    "Personal Injury",
    "Fatal",
]
MIN_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MiB
LOG_INTERVAL_BYTES = 50 * 1024 * 1024  # 50 MiB
CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MiB


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def download_dataset(dest_path: Path, force: bool = False) -> Path:
    """Download Traffic_Violations.csv via streaming HTTP if missing or incomplete."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and dest_path.exists():
        size_bytes = dest_path.stat().st_size
        if size_bytes >= MIN_FILE_SIZE_BYTES:
            print(
                f"[OK] Dataset already exists: {dest_path} "
                f"({size_bytes / (1024 ** 2):.2f} MB)"
            )
            return dest_path
        print(
            f"[WARN] Existing file is smaller than 500 MB "
            f"({size_bytes / (1024 ** 2):.2f} MB). Re-downloading..."
        )

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    print(f"[INFO] Streaming download from:\n  {DATASET_URL}")
    print(f"[INFO] Saving to: {dest_path}")

    downloaded = 0
    next_log_threshold = LOG_INTERVAL_BYTES

    try:
        with requests.get(DATASET_URL, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with open(part_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE_BYTES):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    while downloaded >= next_log_threshold:
                        print(
                            f"  Downloaded {downloaded / (1024 ** 2):.1f} MB...",
                            flush=True,
                        )
                        next_log_threshold += LOG_INTERVAL_BYTES

        if downloaded < MIN_FILE_SIZE_BYTES:
            raise RuntimeError(
                f"Downloaded file is unexpectedly small: "
                f"{downloaded / (1024 ** 2):.2f} MB (< 500 MB)."
            )

        if dest_path.exists():
            dest_path.unlink()
        part_path.rename(dest_path)
        print(
            f"[OK] Download complete: {dest_path} ({downloaded / (1024 ** 2):.2f} MB)"
        )
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise

    return dest_path


def validate_dataset(csv_path: Path) -> pd.DataFrame:
    """Verify the CSV loads cleanly and contains the required target columns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    size_mb = csv_path.stat().st_size / (1024 ** 2)
    if csv_path.stat().st_size < MIN_FILE_SIZE_BYTES:
        raise ValueError(
            f"Dataset size {size_mb:.2f} MB is below the 500 MB completeness threshold."
        )

    sample_df = pd.read_csv(csv_path, nrows=10, low_memory=False)
    missing_cols = [
        col for col in REQUIRED_TARGET_COLUMNS if col not in sample_df.columns
    ]
    if missing_cols:
        raise ValueError(f"Dataset is missing required target columns: {missing_cols}")

    print(f"[OK] Validation passed ({size_mb:.2f} MB, {len(sample_df.columns)} columns).")
    print(f"[INFO] Columns ({len(sample_df.columns)}): {list(sample_df.columns)}")
    return sample_df


def main() -> int:
    root = get_project_root()
    csv_path = root / "data" / "Traffic_Violations.csv"
    download_dataset(csv_path)
    validate_dataset(csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
