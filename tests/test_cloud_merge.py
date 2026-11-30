"""Verify local weather joining by hour/grid without changing workout data."""

import gzip
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.endomondo_process_dataset import (
    ERA5_VARIABLES,
    cloud_initialize,
    cloud_point,
    joined_record,
    merge_cloud_weather,
    sha256,
    summarize_workout,
    summary_rows,
    verified_summary,
)
from tests.workout_fixtures import sources


class CloudMergeTests(unittest.TestCase):
    """Use different locations and reversed row order to detect wrong joins."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.gz"
        self.output = self.root / "weather.gz"
        self.cache = self.root / "cache"
        self.cache.mkdir()
        base = summarize_workout(joined_record(*sources()))
        self.rows = [
            {**base, "workout_id": 2, "latitude": 1, "temperature_c": 15},
            base,
        ]
        with gzip.open(self.source, "wt", encoding="utf-8") as stream:
            for row in self.rows:
                stream.write(json.dumps(row) + "\n")
        self.digest = sha256(self.source)
        self.source.with_suffix(".build.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "matched_workouts": 2,
                    "output_sha256": self.digest,
                }
            )
        )
        with closing(
            sqlite3.connect(self.cache / "cloud-scalars.sqlite")
        ) as c:
            cloud_initialize(c, self.source, self.digest)
            for row in self.rows:
                point = cloud_point(row)
                if point is None:
                    self.fail("Fixture has invalid coordinates/time")
                hour, lat, lon = point
                for variable, kelvin in zip(
                    ERA5_VARIABLES,
                    (303.15, 288.15) if lat != 360 else (293.15, 283.15),
                    strict=True,
                ):
                    c.execute(
                        "INSERT OR IGNORE INTO jobs VALUES (?, ?, ?, ?, ?)",
                        (hour, variable, "fixture-sha", 10, "fixture-time"),
                    )
                    c.execute(
                        "INSERT INTO scalars VALUES (?, ?, ?, ?, ?)",
                        (hour, variable, lat, lon, kelvin),
                    )
            c.commit()

    def merge(self, output=None):
        with redirect_stdout(io.StringIO()):
            with patch("scripts.endomondo_process_dataset.urlopen") as network:
                report = merge_cloud_weather(
                    self.source, output or self.output, self.cache
                )
            network.assert_not_called()
        return report

    def test_correct_grid_join_preserves_order_and_non_weather_fields(self):
        self.merge()
        result = list(summary_rows(self.output))
        weather = {"temperature_c", "relative_humidity_pct"}
        for before, after in zip(self.rows, result, strict=True):
            self.assertEqual(
                {k: v for k, v in before.items() if k not in weather},
                {k: v for k, v in after.items() if k not in weather},
            )
        self.assertEqual(result[0]["temperature_c"], 15)
        self.assertAlmostEqual(result[1]["temperature_c"], 20)
        self.assertAlmostEqual(
            result[1]["relative_humidity_pct"], 52.5413, places=3
        )
        self.assertNotEqual(
            result[0]["relative_humidity_pct"],
            result[1]["relative_humidity_pct"],
        )
        self.assertEqual(sha256(self.source), self.digest)

    def test_in_place_merge_updates_verified_manifest(self):
        report = self.merge(self.source)
        self.assertEqual(verified_summary(self.source), report)
        self.assertEqual(report["weather_source_sha256"], self.digest)
        self.assertNotEqual(report["output_sha256"], self.digest)
        self.assertEqual(
            report["weather_definition"]["counts"]["filled_temperature"], 1
        )

    def test_missing_scalar_rejects_without_replacing_source(self):
        with closing(
            sqlite3.connect(self.cache / "cloud-scalars.sqlite")
        ) as c:
            c.execute(
                "DELETE FROM scalars WHERE variable=?", (ERA5_VARIABLES[1],)
            )
            c.commit()
        with self.assertRaisesRegex(ValueError, "Missing or invalid"):
            self.merge(self.source)
        self.assertEqual(sha256(self.source), self.digest)

    def test_wrong_cache_binding_rejected(self):
        with closing(
            sqlite3.connect(self.cache / "cloud-scalars.sqlite")
        ) as c:
            c.execute("UPDATE metadata SET value='wrong' WHERE key='binding'")
            c.commit()
        with self.assertRaisesRegex(ValueError, "another source"):
            self.merge()
        self.assertFalse(self.output.exists())

    def test_incomplete_downloads_rejected(self):
        with closing(
            sqlite3.connect(self.cache / "cloud-scalars.sqlite")
        ) as c:
            c.execute("DELETE FROM jobs")
            c.commit()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.merge()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
