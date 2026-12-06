"""Compare training-selected KNN and three GMM/decision-tree schemes.

Input: Verified allocated training/testing partitions and a new output folder.
Output: Reproducible validation/test report and locally fitted model bundles.
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.mixture import GaussianMixture
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.endomondo_process_dataset import (  # noqa: E402
    sha256,
    status,
    summary_rows,
)
from scripts.models.gmm_tree_data_validation import (  # noqa: E402  # noqa: E402
    DEFAULT_TRAINING,
    FEATURES,
    experiment_pipeline,
    load_partition,
    load_training,
)
from scripts.models.gmm_tree_internal_validation import select_models  # noqa: E402
from scripts.models.knn_pace_model import (  # noqa: E402
    regression_metrics,
)

SCHEMES = ("context_tree", "gmm_tree", "context_gmm_tree")
TREE_GRID = ((6, 50), (10, 50), (None, 50), (None, 200))


def tree_inputs(context: np.ndarray, probabilities: np.ndarray, scheme: str):
    """Select original context, memberships, or both.

    Input: Shared preprocessed context and GMM posterior probabilities.
    Output: Design matrix for one decision-tree regressor.
    """
    if scheme == "context_tree":
        return context
    if scheme == "gmm_tree":
        return probabilities
    if scheme == "context_gmm_tree":
        return np.column_stack((context, probabilities))
    raise ValueError("Unknown tree scheme")


def fit_selected(x, y, settings, *, seed=42):
    """Refit frozen choices and common preprocessing on all training rows.

    Input: Eligible training arrays and training-only selected settings.
    Output: Four fitted bundles sharing identical training preprocessing.
    """
    preprocess = experiment_pipeline(1).named_steps["preprocess"]
    context = preprocess.fit_transform(x)
    models = {}
    for name, config in settings.items():
        gmm = None
        if name == "knn":
            regressor = experiment_pipeline(config["neighbors"]).named_steps[
                "knn"
            ]
            design = context
        else:
            probabilities = np.empty((len(x), 0))
            if config["components"]:
                gmm = GaussianMixture(
                    n_components=config["components"],
                    covariance_type="diag",
                    n_init=2,
                    reg_covar=1e-5,
                    random_state=seed,
                ).fit(context[:, : len(FEATURES)])
                probabilities = gmm.predict_proba(context[:, : len(FEATURES)])
            design = tree_inputs(context, probabilities, name)
            regressor = DecisionTreeRegressor(
                max_depth=config["max_depth"],
                min_samples_leaf=config["min_samples_leaf"],
                random_state=seed,
            )
        regressor.fit(design, y)
        models[name] = {
            "preprocess": preprocess,
            "gmm": gmm,
            "regressor": regressor,
            "scheme": name,
        }
    return models


def predict_bundle(bundle, x):
    """Predict from frozen preprocessing, GMM, and regressor.

    Input: Trusted in-memory fitted bundle and raw numeric features.
    Output: Pace predictions without fitting any estimator.
    """
    context = bundle["preprocess"].transform(x)
    if bundle["scheme"] == "knn":
        return bundle["regressor"].predict(context)
    gmm = bundle["gmm"]
    probabilities = (
        gmm.predict_proba(context[:, : len(FEATURES)])
        if gmm is not None
        else np.empty((len(x), 0))
    )
    return bundle["regressor"].predict(
        tree_inputs(context, probabilities, bundle["scheme"])
    )


def compare(training: Path, testing: Path, output: Path, *, seed=42):
    """Select on training, freeze all fits, then evaluate allocated testing.

    Input: Verified disjoint partitions, new artifact directory, seed.
    Output: Saved models, checksums, validation scores, and test comparison.
    """
    if output.exists():
        raise ValueError("Use a new output directory")
    train_ids = {r["workout_id"] for r in summary_rows(training)}
    test_ids = {r["workout_id"] for r in summary_rows(testing)}
    if train_ids & test_ids:
        raise ValueError("Training and testing workout IDs overlap")
    x, y, data = load_training(training)
    status("Selecting models using training-only validation")
    validation = select_models(x, y, seed=seed)
    status("Refitting selected settings on all eligible training rows")
    models = fit_selected(x, y, validation["selected"], seed=seed)
    output.mkdir(parents=True)
    hashes = {}
    for name, bundle in models.items():
        path = output / f"{name}.joblib"
        joblib.dump(bundle, path, compress=3)
        hashes[name] = sha256(path)
    status("Evaluating frozen models on allocated testing data")
    test_x, test_y, testing_data = load_partition(testing, partition="testing")
    metrics = {
        name: regression_metrics(test_y, predict_bundle(bundle, test_x))
        for name, bundle in models.items()
    }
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
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main():
    """Run the reproducible four-model comparison.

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
        "--output", type=Path, default=ROOT / "artifacts/gmm-tree-power"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = compare(args.training, args.testing, args.output, seed=args.seed)
    print(json.dumps(report["testing_metrics"], indent=2))


if __name__ == "__main__":
    from scripts.models.gmm_tree_model import main as run

    run()
