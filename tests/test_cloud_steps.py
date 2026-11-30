"""Check scalar-only cloud extraction, one-download pauses, and resumption."""

import gzip
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from scripts.endomondo_process_dataset import (
    cloud_fetch,
    cloud_point,
    cloud_step,
    era5_humidity,
    joined_record,
    sha256,
    summarize_workout,
)
from tests.workout_fixtures import sources

MODULE = "scripts.endomondo_process_dataset"


class CloudStepTests(unittest.TestCase):
    """Use tiny virtual arrays and no network or optional dependencies."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.gz"
        self.cache = self.root / "cache"
        row = summarize_workout(joined_record(*sources()))
        with gzip.open(self.source, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        self.source.with_suffix(".build.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "matched_workouts": 1,
                    "output_sha256": sha256(self.source),
                }
            )
        )
        self.array = MagicMock()
        self.array.__getitem__.return_value = 290.0
        numpy = MagicMock()
        numpy.frombuffer.return_value.reshape.return_value = self.array
        codecs = SimpleNamespace(
            Blosc=lambda: SimpleNamespace(decode=lambda payload: b"decoded")
        )
        self.modules = patch(
            MODULE + ".cloud_modules", return_value=(numpy, codecs)
        )
        self.layout = patch(MODULE + ".cloud_validate_layout", return_value={})
        self.download = patch(MODULE + ".cloud_fetch", return_value=b"field")
        self.modules.start()
        self.layout.start()
        self.fetch = self.download.start()
        self.addCleanup(patch.stopall)

    def step(self):
        with redirect_stdout(io.StringIO()):
            return cloud_step(self.source, self.cache)

    def test_each_invocation_downloads_only_one_field_and_keeps_no_arrays(
        self,
    ):
        original = self.source.read_bytes()
        first = self.step()
        self.assertEqual(first["completed_fields"], 1)
        self.assertEqual(first["total_fields"], 2)
        self.assertEqual(self.fetch.call_count, 1)
        self.assertTrue(
            self.fetch.call_args.args[0].startswith("2m_temperature/")
        )
        second = self.step()
        self.assertEqual(second["completed_fields"], 2)
        self.assertEqual(self.fetch.call_count, 2)
        self.assertTrue(
            self.fetch.call_args.args[0].startswith("2m_dewpoint_temperature/")
        )
        self.step()
        self.assertEqual(self.fetch.call_count, 2)
        self.assertEqual(
            [p.name for p in self.cache.iterdir()], ["cloud-scalars.sqlite"]
        )
        self.assertEqual(self.source.read_bytes(), original)

    def test_failed_extraction_rolls_back_before_resuming(self):
        self.array.__getitem__.side_effect = ValueError("invalid array")
        with self.assertRaisesRegex(ValueError, "invalid array"):
            self.step()
        with closing(
            sqlite3.connect(self.cache / "cloud-scalars.sqlite")
        ) as connection:
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0],
                0,
            )
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM scalars").fetchone()[
                    0
                ],
                0,
            )
        self.array.__getitem__.side_effect = None
        self.assertEqual(self.step()["completed_fields"], 1)

    def test_batch_stops_at_cumulative_target_without_repeating_fields(self):
        self.step()
        with redirect_stdout(io.StringIO()):
            counts = cloud_step(self.source, self.cache, until=2)
            repeated = cloud_step(self.source, self.cache, until=2)
        self.assertEqual(counts["completed_fields"], 2)
        self.assertEqual(repeated["downloaded_bytes"], 0)
        self.assertEqual(self.fetch.call_count, 2)

    def test_changed_source_rejected_without_download(self):
        self.step()
        with closing(
            sqlite3.connect(self.cache / "cloud-scalars.sqlite")
        ) as connection:
            connection.execute(
                "UPDATE metadata SET value='different' WHERE key='binding'"
            )
            connection.commit()
        with self.assertRaisesRegex(ValueError, "another source"):
            self.step()
        self.assertEqual(self.fetch.call_count, 1)

    def test_coordinate_poles_dateline_and_midnight(self):
        row = {
            "latitude": -90,
            "longitude": -180,
            "started_at_utc": "2014-05-31T23:40:00Z",
        }
        point = cloud_point(row)
        self.assertIsNotNone(point)
        if point is not None:
            self.assertEqual(point[1:], (720, 720))
        self.assertIsNone(cloud_point({}))

    def test_humidity_formula_is_retained_for_cloud_values(self):
        humidity = era5_humidity(293.15, 283.15)
        if humidity is None:
            self.fail("Expected valid humidity")
        self.assertAlmostEqual(humidity, 52.5413, places=3)
        self.assertEqual(era5_humidity(273.15, 274.15), 100)
        self.assertIsNone(era5_humidity(None, 273.15))

    def test_production_fetch_honors_backoff_and_retry_after(self):
        headers = Message()
        headers["Retry-After"] = "3"
        error = HTTPError("", 429, "limited", headers, None)
        with patch(MODULE + ".urlopen", side_effect=error):
            with patch(MODULE + ".time.sleep") as sleep:
                with self.assertRaises(HTTPError):
                    cloud_fetch("time/.zattrs")
        self.assertEqual(
            [c.args[0] for c in sleep.call_args_list], [3, 3, 4, 8]
        )


if __name__ == "__main__":
    unittest.main()
