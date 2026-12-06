"""Check training-only skew selection and frozen transformation."""

import unittest

import numpy as np

from scripts.models.gmm_tree_data_validation import SkewPowerTransformer


class PowerTests(unittest.TestCase):
    def test_training_selection_and_frozen_powers(self):
        x = np.column_stack((np.arange(100) ** 3, np.arange(100))).astype(
            float
        )
        transformer = SkewPowerTransformer().fit(x)
        self.assertEqual(transformer.columns_.tolist(), [0])
        power = transformer.power_
        if power is None:
            self.fail("Expected a fitted power transformer for skewed input")
        powers = power.lambdas_.copy()
        transformed = transformer.transform(x)
        np.testing.assert_array_equal(transformed[:, 1], x[:, 1])
        self.assertTrue(np.isfinite(transformed).all())
        transformer.transform(x * 2)
        self.assertIs(transformer.power_, power)
        np.testing.assert_array_equal(powers, power.lambdas_)
