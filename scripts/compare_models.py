"""Compare KNN and power-transformed GMM/tree schemes on shared partitions."""

import argparse
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.endomondo_process_dataset import sha256, status, summary_rows  # noqa: E402 - direct-script path bootstrap
from scripts.models.gmm_tree_data_validation import (  # noqa: E402 - direct-script path bootstrap
    DEFAULT_TRAINING,
    FEATURES,
    load_partition,
    load_training,
)
from scripts.models.gmm_tree_internal_validation import select_models  # noqa: E402 - direct-script path bootstrap
from scripts.models.gmm_tree_model import fit_selected, predict_bundle  # noqa: E402 - direct-script path bootstrap
from scripts.models.knn_pace_model import regression_metrics  # noqa: E402 - direct-script path bootstrap


def compare(
    training: Path, testing: Path, output: Path, *, seed=42, config=None
):
    """Select on training, freeze all fits, then evaluate allocated testing.

    Input: Verified disjoint partitions, new artifact directory, seed.
    Output: Saved models, checksums, validation scores, and test comparison.
    """
    output.mkdir(parents=True, exist_ok=True)
    train_ids = {r["workout_id"] for r in summary_rows(training)}
    test_ids = {r["workout_id"] for r in summary_rows(testing)}
    if train_ids & test_ids:
        raise ValueError("Training and testing workout IDs overlap")
    x, y, data = load_training(training)
    status("Selecting models using training-only validation")
    validation = select_models(x, y, seed=seed, config=config)
    status("Refitting selected settings on all eligible training rows")
    models = fit_selected(x, y, validation["selected"], seed=seed)
    hashes = {}
    for name, bundle in models.items():
        path = output / f"{name}.joblib"
        joblib.dump(bundle, path, compress=3)
        hashes[name] = sha256(path)
    status("Evaluating frozen models on allocated testing data")
    test_x, test_y, testing_data = load_partition(testing, partition="testing")
    predictions = {
        name: predict_bundle(bundle, test_x) for name, bundle in models.items()
    }
    metrics = {
        name: regression_metrics(test_y, predicted)
        for name, predicted in predictions.items()
    }
    from scripts.plot_model_predictions import plot_predictions

    plot_predictions(
        test_x[:, 0], test_y, predictions, output / "pace-comparison.png"
    )
    if hashes != {name: sha256(output / f"{name}.joblib") for name in models}:
        raise ValueError("Model artifacts changed during evaluation")
    report = {
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "gmm_convergence": {
            name: bool(bundle["gmm"].converged_)
            for name, bundle in models.items()
            if bundle["gmm"] is not None
        },
        "training": data,
        "testing": testing_data,
        "validation": validation,
        "testing_metrics": metrics,
        "model_sha256": hashes,
        "training_median_baseline": regression_metrics(
            test_y, np.full(len(test_y), np.median(y))
        ),
        "protocol": {
            "features": FEATURES,
            "label_bounds": [2, 60],
            "preprocessing": "Training-only abs(skew)>1 powers then scaling",
            "gmm_inputs": "Six scaled continuous features; no missing flags",
            "gmm_covariance": "diag",
            "gmm_n_init": 2,
            "gmm_reg_covar": 1e-5,
            "no_workout_overlap": True,
            "test_used_for_tuning": False,
            "limitation": "Inspected workout holdout; runners overlap",
        },
    }
    existing = output / "result.json"
    if existing.exists():
        previous = json.loads(existing.read_text(encoding="utf-8"))
        history = previous.pop("run_history", [])
        report["run_history"] = [*history, previous]
    (output / "result.tmp").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "result.tmp").replace(output / "result.json")
    return report


def main():
    """Run the reproducible two-model comparison.

    Input: CLI partition paths, seed, and new artifact directory.
    Output: Local report/models and console progress.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument(
        "--testing",
        type=Path,
        default=ROOT
        / "training-data/model-training/testing/testing-workouts.json.gz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/model-comparison-report",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--config", type=Path, help="Independent model grids JSON"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) if args.config else None
    report = compare(
        args.training, args.testing, args.output, seed=args.seed, config=config
    )
    print(json.dumps(report["testing_metrics"], indent=2))


if __name__ == "__main__":
    main()
