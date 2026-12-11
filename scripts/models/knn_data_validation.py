"""Validate workout features and filter verified dataset partitions.

Input: Workout dictionaries or checksum-verified gzip partitions.
Output: Numeric feature arrays, labels, and quality statistics.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.endomondo_process_dataset import (  # noqa: E402 - direct-script path bootstrap
    numeric,
    sha256,
    summary_rows,
    verified_summary,
)

FEATURES = (
    "distance_miles",
    "elevation_gain_m",
    "elevation_loss_m",
    "average_heart_rate_bpm",
    "temperature_c",
    "relative_humidity_pct",
)
TARGET = "pace_min_per_mile"
DEFAULT_TRAINING = (
    ROOT
    / "training-data/model-training/processed/final/training-workouts.json.gz"
)


def feature_vector(row: dict[str, Any]) -> list[float]:
    """Select numeric context only; encode missing/invalid predictors as NaN.

    Input: Workout dictionary, including optional unused metadata.
    Output: Six values in fixed model feature order.
    """
    values = []
    for name in FEATURES:
        value = numeric(row.get(name))
        if value is not None and name != "temperature_c" and value < 0:
            value = None
        if name in {"distance_miles", "average_heart_rate_bpm"} and value == 0:
            value = None
        if (
            name == "relative_humidity_pct"
            and value is not None
            and value > 100
        ):
            value = None
        values.append(float("nan") if value is None else value)
    return values


def load_partition(
    path: Path, *, partition: str, min_pace: float = 2, max_pace: float = 60
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read a verified allocated partition and apply explicit label bounds.

    Input: Partition path and inclusive min/max pace in minutes per mile.
    Output: X, y, and aggregate retained/excluded/missing-input statistics.
    """
    if not 0 <= min_pace < max_pace or not math.isfinite(max_pace):
        raise ValueError("Pace bounds must be finite and 0 <= min < max")
    manifest = verified_summary(path)
    if manifest.get("partition") != partition:
        raise ValueError(f"Expected a {partition} partition")
    inputs, labels = [], []
    counts = {
        "source_records": manifest["matched_workouts"],
        "excluded_target": 0,
        "excluded_distance": 0,
    }
    for row in summary_rows(path):
        target = numeric(row.get(TARGET), 0)
        if target is None or target <= 0 or not min_pace <= target <= max_pace:
            counts["excluded_target"] += 1
            continue
        vector = feature_vector(row)
        if math.isnan(vector[0]):
            counts["excluded_distance"] += 1
            continue
        inputs.append(vector)
        labels.append(target)
    if sha256(path) != manifest["output_sha256"]:
        raise ValueError("Partition data changed while loading")
    if not labels or (partition == "training" and len(labels) < 10):
        raise ValueError("At least ten usable training workouts are required")
    x = np.asarray(inputs, dtype=np.float64)
    if partition == "training" and np.isnan(x).all(axis=0).any():
        raise ValueError("Cannot learn a predictor that is entirely missing")
    counts["used_records"] = len(labels)
    return (
        x,
        np.asarray(labels, dtype=np.float64),
        {
            **counts,
            "source_sha256": manifest["output_sha256"],
            "pace_bounds_inclusive": [min_pace, max_pace],
            "missing_predictors": dict(
                zip(FEATURES, np.isnan(x).sum(axis=0).tolist(), strict=True)
            ),
        },
    )


def load_training(
    path: Path, *, min_pace: float = 2, max_pace: float = 60
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load the allocated training partition only.

    Input: Verified training path and fixed quality bounds.
    Output: Features, labels, and inclusion statistics.
    """
    return load_partition(
        path, partition="training", min_pace=min_pace, max_pace=max_pace
    )


def main() -> None:
    """Inspect training quality without fitting or changing the dataset.

    Input: Training archive and fixed label bounds from CLI.
    Output: Aggregate inclusion and missing-feature statistics on stdout.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument("--min-pace", type=float, default=2)
    parser.add_argument("--max-pace", type=float, default=60)
    args = parser.parse_args()
    _, _, report = load_training(
        args.training, min_pace=args.min_pace, max_pace=args.max_pace
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
