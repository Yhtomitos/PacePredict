"""Verify aggregate report rendering without changing source reports."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.view_model_report import render_report


class ReportViewerTests(unittest.TestCase):
    def test_labels_values_escaping_and_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            source = json.dumps(
                {"testing_metrics": {"<model>": {"mae_min_per_mile": 1.25}}}
            )
            path.write_text(source)
            page = render_report(path)
            self.assertIn("<th>model</th>", page)
            self.assertIn("MAE (min/mile)", page)
            self.assertIn("1.2500", page)
            self.assertIn("&lt;model&gt;", page)
            self.assertEqual(path.read_text(), source)

    def test_invalid_metrics_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            for value in [-1, True, "bad", None]:
                path.write_text(
                    json.dumps(
                        {
                            "testing_metrics": {
                                "model": {"mae_min_per_mile": value}
                            }
                        }
                    )
                )
                with self.assertRaises(ValueError):
                    render_report(path)


class TuningTests(unittest.TestCase):
    def test_parameter_validation(self):
        from scripts.view_model_report import default_config, validate_config

        validate_config(default_config())
        for options in [
            {"neighbors": [0]},
            {"neighbors": []},
            {"neighbors": [True]},
            {"unknown": [1]},
        ]:
            with self.assertRaises(ValueError):
                validate_config({"knn": options})
        with self.assertRaises(ValueError):
            validate_config({"gmm_context_tree": {"tree_grid": [[-1, 2]]}})
