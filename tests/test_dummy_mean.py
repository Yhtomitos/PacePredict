"""Verify the training-mean dummy baseline alongside GMM context."""

import unittest

import numpy as np

from scripts.models.gmm_tree_internal_validation import select_models
from scripts.models.gmm_tree_model import fit_selected, predict_bundle
from scripts.view_model_report import default_config, validate_config


class DummyMeanTests(unittest.TestCase):
    def test_dummy_predicts_training_mean_without_gmm(self):
        x = np.random.default_rng(42).normal(size=(100, 6))
        y = 8 + x[:, 0]
        report = select_models(
            x,
            y,
            config={
                "knn": {"neighbors": [3]},
                "dummy_mean": {},
                "gmm_context_tree": {"components": [2], "tree_grid": [[3, 5]]},
            },
        )
        self.assertEqual(
            set(report["selected"]),
            {"knn", "dummy_mean", "gmm_context_tree"},
        )
        models = fit_selected(x, y, report["selected"])
        self.assertIsNone(models["dummy_mean"]["gmm"])
        np.testing.assert_allclose(
            predict_bundle(models["dummy_mean"], x), np.mean(y)
        )
        self.assertEqual(
            models["gmm_context_tree"]["regressor"].n_features_in_, 2
        )
        self.assertTrue(
            np.isfinite(predict_bundle(models["dummy_mean"], x)).all()
        )
        self.assertIn("dummy_mean", default_config())
        validate_config(default_config())
