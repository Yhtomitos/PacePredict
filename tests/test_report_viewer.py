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
                {
                    "testing_metrics": {
                        "<model>": {
                            "rmse_min_per_mile": 1.25,
                            "mae_min_per_mile": 0.75,
                        }
                    }
                }
            )
            path.write_text(source)
            page = render_report(path)
            self.assertIn("<th>model</th>", page)
            self.assertIn("RMSE (min/mile)", page)
            self.assertIn("1.2500", page)
            self.assertNotIn("0.7500", page)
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
                                "model": {"rmse_min_per_mile": value}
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
            validate_config({"gmm_tree": {"tree_grid": [[-1, 2]]}})


class SnapshotUpdateTests(unittest.TestCase):
    def test_chart_and_configuration_share_poll_response(self):
        source = (
            Path(__file__).resolve().parents[1]
            / "scripts/view_model_report.py"
        ).read_text(encoding="utf-8")
        self.assertIn("id='configuration-details'", source)
        self.assertIn("JSON.stringify(configuration, null, 2)", source)
        self.assertIn("selected: report.validation?.selected", source)
        self.assertIn("if (updateInProgress) return", source)


class ReportConfigurationTests(unittest.TestCase):
    def test_latest_search_and_selected_fallback(self):
        from scripts.view_model_report import report_config

        config = report_config(
            {
                "validation": {
                    "search_config": {"knn": {"neighbors": [7, 11]}},
                    "selected": {
                        "gmm_context_tree": {
                            "components": 2,
                            "max_depth": 4,
                            "min_samples_leaf": 20,
                        }
                    },
                }
            }
        )
        self.assertIn([7, 11], config["knn"].values())
        self.assertEqual(config["gmm_context_tree"]["tree_grid"], [[4, 20]])


class SelectedCandidateTests(unittest.TestCase):
    def test_selected_validation_score_is_displayed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(
                json.dumps(
                    {
                        "testing_metrics": {
                            "gmm_context_tree": {"rmse_min_per_mile": 9.0}
                        },
                        "validation": {
                            "selected": {
                                "gmm_context_tree": {
                                    "rmse_min_per_mile": 2.0,
                                    "max_depth": 6,
                                }
                            }
                        },
                    }
                )
            )
            page = render_report(path)
            self.assertIn("2.0000", page)
            self.assertNotIn("9.0000", page)
            self.assertNotIn("max_depth", page)
            self.assertEqual(page.count("<td>"), 2)
