"""Validate benchmark selection and retries without external traffic."""

import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from tests.benchmark_cloud_era5 import fetch, sample_workouts


class CloudBenchmarkTests(unittest.TestCase):
    """Check selection failures and rate-limit handling."""

    def test_empty_selection_rejected(self):
        with patch("tests.benchmark_cloud_era5.summary_rows", return_value=[]):
            with self.assertRaisesRegex(ValueError, "No eligible"):
                sample_workouts(Path("unused.gz"), 32)

    def test_selection_spans_years(self):
        rows = [
            {
                "latitude": 10,
                "longitude": 20,
                "started_at_utc": f"{year}-01-01T00:00:00Z",
            }
            for year in range(2000, 2010)
        ]
        with patch(
            "tests.benchmark_cloud_era5.summary_rows", return_value=rows
        ):
            selected, eligible, hours = sample_workouts(Path("unused.gz"), 3)
        self.assertEqual((len(selected), eligible, hours), (3, 10, 10))
        self.assertEqual(len({hour for _, hour in selected}), 3)

    def test_rate_limits_back_off(self):
        error = HTTPError("", 429, "limited", Message(), None)
        with patch("tests.benchmark_cloud_era5.urlopen", side_effect=error):
            with patch("tests.benchmark_cloud_era5.time.sleep") as sleep:
                with self.assertRaises(HTTPError):
                    fetch("time/.zattrs")
        self.assertEqual(
            [c.args[0] for c in sleep.call_args_list], [1, 2, 4, 8]
        )


if __name__ == "__main__":
    unittest.main()
