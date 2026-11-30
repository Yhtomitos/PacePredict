"""
Train and use a KNN running-pace baseline.

Input: Verified training-partition gzip JSONL, or a prediction feature object.
Output: Local fitted pipeline, validation report, or pace in minutes per mile.
"""

import argparse
import json
import math
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from numpy.typing import ArrayLike
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.endomondo_process_dataset import (  # noqa: E402
    numeric,
    publish_file,
    sha256,
    status,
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
    """Read only a verified training partition and apply explicit label bounds.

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
        raise ValueError("Training data changed while loading")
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


def make_pipeline(neighbors: int) -> Pipeline:
    """Build training-fitted numeric geometry plus unscaled missing flags.

    Input: Positive number of neighbors.
    Output: Unfitted sklearn Pipeline using inverse-distance Euclidean KNN.
    """
    if type(neighbors) is not int or neighbors < 1:
        raise ValueError("Neighbor count must be a positive integer")
    numeric_steps = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scale", StandardScaler()),
        ]
    )
    return Pipeline(
        [
            (
                "preprocess",
                FeatureUnion(
                    [
                        ("numeric", numeric_steps),
                        (
                            "missing",
                            MissingIndicator(features="all"),
                        ),
                    ]
                ),
            ),
            (
                "knn",
                KNeighborsRegressor(
                    n_neighbors=neighbors,
                    weights="distance",
                    metric="euclidean",
                    algorithm="auto",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def regression_metrics(actual: ArrayLike, predicted: ArrayLike) -> dict:
    """Compute pace errors in the label's original units.

    Input: Actual and predicted minutes-per-mile arrays.
    Output: MAE and RMSE in minutes per mile.
    """
    return {
        "mae_min_per_mile": float(mean_absolute_error(actual, predicted)),
        "rmse_min_per_mile": float(
            math.sqrt(mean_squared_error(actual, predicted))
        ),
    }


def fit_knn(
    training: Path,
    output: Path,
    *,
    neighbors: int = 50,
    min_pace: float = 2,
    max_pace: float = 60,
) -> dict[str, Any]:
    """Fit a fixed KNN configuration on all eligible allocated training rows.

    Input: Training path, new artifact directory, fixed k and label bounds.
    Output: Saved fitted pipeline and aggregate training provenance.
    """
    if output.exists():
        raise ValueError("Use a new output directory to preserve prior models")
    x, y, data = load_training(training, min_pace=min_pace, max_pace=max_pace)
    if type(neighbors) is not int or not 1 <= neighbors <= len(y):
        raise ValueError("Neighbor count must fit within the training size")
    model = make_pipeline(neighbors).fit(x, y)
    report = {
        "model": "scikit-learn distance-weighted KNN regression",
        "features": FEATURES,
        "target": TARGET,
        "data": data,
        "selected_neighbors": neighbors,
        "training_median_pace": float(np.median(y)),
        "validation": {
            "scheme": "No internal holdout; fixed configuration fitted on "
            "all eligible training rows",
            "fitting_records": len(y),
            "validation_records": 0,
            "reserved_testing_evaluated": False,
        },
        "preprocessing": "Training-fitted median imputation and scaling; "
        "six unscaled missing flags; no IDs, timestamps, or coordinates",
        "evaluation_scope": "Allocated holdout; runners may overlap; "
        "not unseen-runner or chronological evaluation; "
        "testing is a separate frozen-model evaluation",
        "heart_rate_contract": "Measured HR, or population-median "
        "imputation; do not substitute an assumed pre-run measured HR",
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    save_model(model, report, output)
    status("KNN model saved", neighbors=neighbors, training_records=len(y))
    return report


def save_model(model: Pipeline, report: dict[str, Any], output: Path) -> None:
    """Stage a local fitted model and its checksum-bearing report.

    Input: Fitted sklearn pipeline, aggregate provenance, and new output path.
    Output: model.joblib and report.json; training examples remain local.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)
        joblib.dump(
            {
                "pipeline": model,
                "features": FEATURES,
                "schema_version": 1,
                "sklearn_version": sklearn.__version__,
            },
            staging / "model.joblib",
            compress=3,
        )
        report["model_sha256"] = sha256(staging / "model.joblib")
        (staging / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        output.mkdir()
        for name in ("model.joblib", "report.json"):
            publish_file(staging / name, output / name)


def load_model(model_path: Path) -> dict[str, Any]:
    """Load a trusted local sklearn artifact with schema/version checks.

    Input: Locally produced model.joblib path.
    Output: Fitted pipeline bundle; loading never refits it.
    """
    # Loading joblib executes code; use only trusted locally trained files.
    bundle = joblib.load(model_path)  # nosec B301
    if (
        bundle.get("schema_version") != 1
        or tuple(bundle.get("features", ())) != FEATURES
        or bundle.get("sklearn_version") != sklearn.__version__
    ):
        raise ValueError("Model schema or scikit-learn version mismatch")
    return bundle


def predict_pace(model_path: Path, row: dict[str, Any]) -> float:
    """Predict pace using a locally trained artifact and contextual features.

    Input: Trusted local model.joblib and one feature dictionary.
    Output: Finite positive predicted pace in minutes per mile.
    """
    bundle = load_model(model_path)
    vector = feature_vector(row)
    if math.isnan(vector[0]):
        raise ValueError("Prediction requires a positive distance in miles")
    predicted = float(bundle["pipeline"].predict(np.asarray([vector]))[0])
    if not math.isfinite(predicted) or predicted <= 0:
        raise ValueError("Model returned an invalid pace")
    return predicted


def evaluate_knn(
    artifacts: Path, training: Path, testing: Path
) -> dict[str, Any]:
    """Score a frozen model only on the allocated, disjoint testing partition.

    Input: Local artifacts, original training archive, and testing archive.
    Output: Test metrics appended to the report; model bytes stay unchanged.
    """
    report_path = artifacts / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    model_path = artifacts / "model.joblib"
    digest = sha256(model_path)
    if digest != report["model_sha256"]:
        raise ValueError("Model checksum differs from its training report")
    training_report = verified_summary(training)
    if (
        training_report.get("partition") != "training"
        or training_report["output_sha256"] != report["data"]["source_sha256"]
    ):
        raise ValueError("Training provenance differs from the fitted model")
    training_ids = {row["workout_id"] for row in summary_rows(training)}
    testing_ids = {row["workout_id"] for row in summary_rows(testing)}
    if training_ids & testing_ids:
        raise ValueError("Training and testing workout IDs overlap")
    low, high = report["data"]["pace_bounds_inclusive"]
    x, y, data = load_partition(
        testing, partition="testing", min_pace=low, max_pace=high
    )
    model = load_model(model_path)["pipeline"]
    predicted = model.predict(x)
    result = {
        "partition": "testing",
        "data": data,
        "metrics": regression_metrics(y, predicted),
        "training_median_baseline": regression_metrics(
            y, np.full(len(y), report["training_median_pace"])
        ),
        "model_sha256": digest,
        "no_workout_overlap": True,
        "preprocessing_refitted": False,
        "parameters_tuned_on_test": False,
    }
    if sha256(model_path) != digest:
        raise ValueError("Model changed during testing")
    report["testing"] = result
    report["validation"]["reserved_testing_evaluated"] = True
    with tempfile.TemporaryDirectory(dir=artifacts) as tmp:
        staging = Path(tmp) / "report.json"
        staging.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        publish_file(staging, report_path)
    return result


def main() -> None:
    """Route explicit training and local prediction commands.

    Input: CLI train/predict arguments.
    Output: Model artifacts or one JSON pace prediction.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--training", type=Path, default=DEFAULT_TRAINING)
    train.add_argument("--output", type=Path, default=ROOT / "artifacts/knn")
    train.add_argument("--neighbors", type=int, default=50)
    train.add_argument("--min-pace", type=float, default=2)
    train.add_argument("--max-pace", type=float, default=60)
    evaluate = modes.add_parser("evaluate")
    evaluate.add_argument("--training", type=Path, default=DEFAULT_TRAINING)
    evaluate.add_argument(
        "--testing",
        type=Path,
        default=ROOT
        / "training-data/model-training/testing/testing-workouts.json.gz",
    )
    evaluate.add_argument(
        "--artifacts", type=Path, default=ROOT / "artifacts/knn"
    )
    predict = modes.add_parser("predict")
    predict.add_argument(
        "--model", type=Path, default=ROOT / "artifacts/knn/model.joblib"
    )
    predict.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train":
        fit_knn(
            args.training,
            args.output,
            neighbors=args.neighbors,
            min_pace=args.min_pace,
            max_pace=args.max_pace,
        )
    elif args.mode == "evaluate":
        print(
            json.dumps(
                evaluate_knn(args.artifacts, args.training, args.testing),
                indent=2,
                allow_nan=False,
            )
        )
    else:
        row = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(row, dict):
            parser.error("Prediction input must be one JSON object")
        print(
            json.dumps(
                {TARGET: predict_pace(args.model, row)}, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
