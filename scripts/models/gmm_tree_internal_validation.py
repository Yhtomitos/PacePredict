"""Select GMM/tree settings on a training-only internal holdout."""

from typing import Any

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from scripts.models.gmm_tree_data_validation import (
    FEATURES,
    experiment_pipeline,
)
from scripts.models.knn_pace_model import regression_metrics


def knn_candidates(config):
    """Normalize neighbour spellings and validate positive candidate counts."""
    knn_options = config.get("knn", {})
    if "neighbours" in knn_options:
        supplied = knn_options.pop("neighbours")
        if "neighbors" in knn_options and knn_options["neighbors"] != supplied:
            raise ValueError("Conflicting neighbors and neighbours grids")
        knn_options["neighbors"] = supplied
    candidates = knn_options.get("neighbors", [5, 15, 25, 50])
    if not candidates or any(type(k) is not int or k < 1 for k in candidates):
        raise ValueError("KNN neighbors must be positive integer candidates")
    return candidates


def select_models(
    x, y, *, seed=42, components=(2, 4, 8), config=None
) -> dict[str, Any]:
    """Select all settings using the same training-only 80/20 holdout.

    Input: Eligible training X/y, deterministic seed, component candidates.
    Output: Selected settings and complete candidate validation scores.
    """
    from scripts.models.gmm_tree_model import SCHEMES, TREE_GRID, tree_inputs

    config = {name: dict(options) for name, options in (config or {}).items()}
    candidates = knn_candidates(config)
    unknown = set(config) - {"knn", "dummy_mean", *SCHEMES}
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}")
    fit_ids, val_ids = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=seed
    )
    preprocessing = experiment_pipeline(1).named_steps["preprocess"]
    a = preprocessing.fit_transform(x[fit_ids])
    b = preprocessing.transform(x[val_ids])
    scores = {name: [] for name in ("knn", "dummy_mean", *SCHEMES)}
    for k in candidates:
        if k > len(fit_ids):
            continue
        knn = experiment_pipeline(k).named_steps["knn"].fit(a, y[fit_ids])
        scores["knn"].append(
            {
                "neighbors": k,
                **regression_metrics(y[val_ids], knn.predict(b)),
            }
        )
    dummy = DummyRegressor(strategy="mean").fit(a, y[fit_ids])
    scores["dummy_mean"].append(
        {
            "strategy": "mean",
            **regression_metrics(y[val_ids], dummy.predict(b)),
        }
    )
    if not scores["knn"]:
        raise ValueError("No KNN candidates fit the internal training size")
    # Each scheme can independently restrict its component and tree grid.
    component_grid = sorted(
        set(
            c
            for name in SCHEMES
            for c in config.get(name, {}).get("components", components)
        )
    )
    for count in component_grid:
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
        schemes = SCHEMES
        for scheme in schemes:
            options = config.get(scheme, {})
            if count and count not in options.get("components", components):
                continue
            grid = options.get("tree_grid", TREE_GRID)
            for depth, leaf in grid:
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
        "search_config": config,
        "selection_metric": "rmse_min_per_mile",
        "seed": seed,
        "fitting_records": len(fit_ids),
        "validation_records": len(val_ids),
        "candidates": scores,
        "selected": {
            name: min(rows, key=lambda row: row["rmse_min_per_mile"])
            for name, rows in scores.items()
        },
    }
