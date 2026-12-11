"""Verify the restored context-only baseline alongside GMM context."""

import unittest

import numpy as np

from scripts.models.gmm_tree_internal_validation import select_models
from scripts.models.gmm_tree_model import fit_selected, predict_bundle
from scripts.view_model_report import default_config, validate_config


class ContextTreeTests(unittest.TestCase):
    def test_restored_scheme_receives_context_without_gmm(self):
        x = np.random.default_rng(42).normal(size=(100, 6))
        y = 8 + x[:, 0]
        report = select_models(
            x,
            y,
            config={
                "knn": {"neighbors": [3]},
                "context_tree": {"tree_grid": [[3, 5]]},
                "gmm_context_tree": {"components": [2], "tree_grid": [[3, 5]]},
            },
        )
        self.assertEqual(
            set(report["selected"]),
            {"knn", "context_tree", "gmm_context_tree"},
        )
        models = fit_selected(x, y, report["selected"])
        self.assertIsNone(models["context_tree"]["gmm"])
        self.assertEqual(
            models["context_tree"]["regressor"].n_features_in_, 12
        )
        self.assertEqual(
            models["gmm_context_tree"]["regressor"].n_features_in_, 2
        )
        self.assertTrue(
            np.isfinite(predict_bundle(models["context_tree"], x)).all()
        )
        self.assertIn("context_tree", default_config())
        validate_config(default_config())
