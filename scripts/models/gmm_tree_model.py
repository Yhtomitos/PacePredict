"""Compare training-selected KNN and three GMM/decision-tree schemes.

Input: Verified allocated training/testing partitions and a new output folder.
Output: Reproducible validation/test report and locally fitted model bundles.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.models.gmm_tree_data_validation import (  # noqa: E402  # noqa: E402
    FEATURES,
    experiment_pipeline,
)

SCHEMES = ("context_tree", "gmm_context_tree", "context_gmm_tree")
TREE_GRID = ((6, 50), (10, 50), (None, 50), (None, 200))


def tree_inputs(context: np.ndarray, probabilities: np.ndarray, scheme: str):
    """Select original context, memberships, or both.

    Input: Shared preprocessed context and GMM posterior probabilities.
    Output: Design matrix for one decision-tree regressor.
    """
    if scheme == "context_tree":
        return context
    if scheme == "gmm_context_tree":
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
