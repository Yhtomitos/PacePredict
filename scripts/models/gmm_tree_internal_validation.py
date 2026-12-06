"""Select GMM/tree settings on a training-only internal holdout."""

from typing import Any

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from scripts.models.gmm_tree_data_validation import (
    FEATURES,
    experiment_pipeline,
)
from scripts.models.knn_pace_model import regression_metrics


def select_models(x, y, *, seed=42, components=(2, 4, 8)) -> dict[str, Any]:
    """Select all settings using the same training-only 80/20 holdout.

    Input: Eligible training X/y, deterministic seed, component candidates.
    Output: Selected settings and complete candidate validation scores.
    """
    from scripts.models.gmm_tree_model import SCHEMES, TREE_GRID, tree_inputs

    fit_ids, val_ids = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=seed
    )
    preprocessing = experiment_pipeline(1).named_steps["preprocess"]
    a = preprocessing.fit_transform(x[fit_ids])
    b = preprocessing.transform(x[val_ids])
    scores = {name: [] for name in ("knn", *SCHEMES)}
    for k in (5, 15, 25, 50):
        if k > len(fit_ids):
            continue
        knn = experiment_pipeline(k).named_steps["knn"].fit(a, y[fit_ids])
        scores["knn"].append(
            {
                "neighbors": k,
                **regression_metrics(y[val_ids], knn.predict(b)),
            }
        )
    for count in (0, *components):
        if count:
            gmm = GaussianMixture(
                n_components=count,
                covariance_type="diag",
                n_init=2,
                reg_covar=1e-5,
                random_state=seed,
            ).fit(a[:, : len(FEATURES)])
            p = gmm.predict_proba(a[:, : len(FEATURES)])
            q = gmm.predict_proba(b[:, : len(FEATURES)])
        else:
            p, q = np.empty((len(a), 0)), np.empty((len(b), 0))
        schemes = SCHEMES[1:] if count else SCHEMES[:1]
        for scheme in schemes:
            for depth, leaf in TREE_GRID:
                tree = DecisionTreeRegressor(
                    max_depth=depth, min_samples_leaf=leaf, random_state=seed
                ).fit(tree_inputs(a, p, scheme), y[fit_ids])
                scores[scheme].append(
                    {
                        "components": count,
                        "max_depth": depth,
                        "min_samples_leaf": leaf,
                        **regression_metrics(
                            y[val_ids], tree.predict(tree_inputs(b, q, scheme))
                        ),
                    }
                )
    return {
        "seed": seed,
        "fitting_records": len(fit_ids),
        "validation_records": len(val_ids),
        "candidates": scores,
        "selected": {
            name: min(rows, key=lambda row: row["mae_min_per_mile"])
            for name, rows in scores.items()
        },
    }
