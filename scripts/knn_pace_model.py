"""Train and use a scikit-learn KNN running-pace baseline.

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
from sklearn.dummy import DummyRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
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


def load_training(
    path: Path, *, min_pace: float = 2, max_pace: float = 60
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read only a verified training partition and apply explicit label bounds.

    Input: Partition path and inclusive min/max pace in minutes per mile.
    Output: X, y, and aggregate retained/excluded/missing-input statistics.
    """
    if not 0 <= min_pace < max_pace or not math.isfinite(max_pace):
        raise ValueError("Pace bounds must be finite and 0 <= min < max")
    manifest = verified_summary(path)
    if manifest.get("partition") != "training":
        raise ValueError("Model fitting requires a training partition")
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
    if len(labels) < 10:
        raise ValueError("At least ten usable training workouts are required")
    x = np.asarray(inputs, dtype=np.float64)
    if np.isnan(x).all(axis=0).any():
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
    candidates: tuple[int, ...] = (5, 15, 25, 50),
    seed: int = 42,
    min_pace: float = 2,
    max_pace: float = 60,
) -> dict[str, Any]:
    """Select k internally and refit without reading reserved testing data.

    Input: Training path, new artifact directory, k candidates, seed, bounds.
    Output: Saved fitted pipeline and aggregate internal-validation report.
    """
    if output.exists():
        raise ValueError("Use a new output directory to preserve prior models")
    x, y, data = load_training(training, min_pace=min_pace, max_pace=max_pace)
    x_fit, x_valid, y_fit, y_valid = train_test_split(
        x, y, test_size=0.2, random_state=seed
    )
    choices = sorted(set(candidates))
    if not choices or any(
        type(k) is not int or not 1 <= k <= len(y_fit) for k in choices
    ):
        raise ValueError("Each k must fit within the internal training size")
    if np.isnan(x_fit).all(axis=0).any():
        raise ValueError("An internal fitting predictor is entirely missing")
    scores = []
    for k in choices:
        model = make_pipeline(k)
        model.fit(x_fit, y_fit)
        score = {
            "neighbors": k,
            **regression_metrics(y_valid, model.predict(x_valid)),
        }
        scores.append(score)
        status("KNN internal validation", **score)
    best = min(
        scores,
        key=lambda score: (score["mae_min_per_mile"], score["neighbors"]),
    )
    baseline = DummyRegressor(strategy="median").fit(x_fit, y_fit)
    model = make_pipeline(best["neighbors"]).fit(x, y)
    report = {
        "model": "scikit-learn distance-weighted KNN regression",
        "features": FEATURES,
        "target": TARGET,
        "data": data,
        "selected_neighbors": best["neighbors"],
        "seed": seed,
        "validation": {
            "scheme": "Seeded 80/20 split within training only",
            "fitting_records": len(y_fit),
            "validation_records": len(y_valid),
            "candidates": scores,
            "selected": best,
            "median_baseline": regression_metrics(
                y_valid, baseline.predict(x_valid)
            ),
            "reserved_testing_evaluated": False,
        },
        "preprocessing": "Training-fitted median imputation and scaling; "
        "six unscaled missing flags; no IDs, timestamps, or coordinates",
        "evaluation_scope": "Workout-level validation; runners may overlap; "
        "not unseen-runner or chronological evaluation; "
        "selection score is not final testing",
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
    status(
        "KNN model saved", neighbors=best["neighbors"], training_records=len(y)
    )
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


def predict_pace(model_path: Path, row: dict[str, Any]) -> float:
    """Predict pace using a locally trained artifact and contextual features.

    Input: Trusted local model.joblib and one feature dictionary.
    Output: Finite positive predicted pace in minutes per mile.
    """
    # Loading joblib executes code; use only trusted locally trained files.
    bundle = joblib.load(model_path)  # nosec B301
    if (
        bundle.get("schema_version") != 1
        or tuple(bundle.get("features", ())) != FEATURES
        or bundle.get("sklearn_version") != sklearn.__version__
    ):
        raise ValueError("Model schema or scikit-learn version mismatch")
    vector = feature_vector(row)
    if math.isnan(vector[0]):
        raise ValueError("Prediction requires a positive distance in miles")
    predicted = float(bundle["pipeline"].predict(np.asarray([vector]))[0])
    if not math.isfinite(predicted) or predicted <= 0:
        raise ValueError("Model returned an invalid pace")
    return predicted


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
    train.add_argument(
        "--neighbors", type=int, nargs="+", default=[5, 15, 25, 50]
    )
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--min-pace", type=float, default=2)
    train.add_argument("--max-pace", type=float, default=60)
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
            candidates=tuple(args.neighbors),
            seed=args.seed,
            min_pace=args.min_pace,
            max_pace=args.max_pace,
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
