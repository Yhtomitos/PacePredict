"""Verify comparison isolation, shared preprocessing, and GMM routing."""

import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import train_test_split

from scripts.models.compare_gmm_tree import (
    fit_selected,
    predict_bundle,
    select_models,
    tree_inputs,
)


class ComparisonTests(unittest.TestCase):
    """Use synthetic arrays without reading real training or testing files."""

    def test_shared_training_preprocessing_and_frozen_prediction(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 6))
        x[0, 3] = np.nan
        y = 8 + x[:, 0] / 3
        settings = {
            "knn": {"neighbors": 5},
            **{
                name: {
                    "components": count,
                    "max_depth": 3,
                    "min_samples_leaf": 5,
                }
                for name, count in (
                    ("context_tree", 0),
                    ("gmm_tree", 2),
                    ("context_gmm_tree", 2),
                )
            },
        }
        models = fit_selected(x, y, settings)
        shared = models["knn"]["preprocess"]
        for model in models.values():
            self.assertIs(model["preprocess"], shared)
        with (
            patch(
                "sklearn.pipeline.Pipeline.fit",
                side_effect=AssertionError("Prediction refit"),
            ),
            patch(
                "sklearn.mixture.GaussianMixture.fit",
                side_effect=AssertionError("Prediction GMM fit"),
            ),
        ):
            for model in models.values():
                self.assertTrue(
                    np.isfinite(predict_bundle(model, x[:5])).all()
                )
        self.assertEqual(
            models["context_tree"]["regressor"].n_features_in_, 12
        )
        self.assertEqual(models["gmm_tree"]["regressor"].n_features_in_, 2)
        self.assertEqual(
            models["context_gmm_tree"]["regressor"].n_features_in_, 14
        )

    def test_selection_fits_preprocessing_only_on_internal_fit_rows(self):
        x = np.random.default_rng(5).normal(size=(100, 6))
        y = 8 + x[:, 0]
        fitted = []
        from scripts.models.compare_gmm_tree import make_pipeline

        def capture(k):
            pipeline = make_pipeline(k)
            preprocess = pipeline.named_steps["preprocess"]
            original = preprocess.fit_transform

            def record(values, *args, **kwargs):
                fitted.append(values.copy())
                return original(values, *args, **kwargs)

            preprocess.fit_transform = record
            return pipeline

        with patch("scripts.models.compare_gmm_tree.make_pipeline", capture):
            report = select_models(x, y, components=(2,))
        fit_ids, _ = train_test_split(
            np.arange(100), test_size=0.2, random_state=42
        )
        self.assertEqual(len(fitted), 1)
        np.testing.assert_array_equal(fitted[0], x[fit_ids])
        self.assertEqual(report["validation_records"], 20)
        self.assertEqual(
            set(report["selected"]),
            {"knn", "context_tree", "gmm_tree", "context_gmm_tree"},
        )
        with self.assertRaisesRegex(ValueError, "Unknown"):
            tree_inputs(x, x, "invalid")


if __name__ == "__main__":
    unittest.main()
