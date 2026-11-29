"""Validate automatic ERA5 planning, caching, retries, and NetCDF matching."""

import gzip
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.endomondo_process_dataset import (
    ERA5_DATASET,
    cached_era5_file,
    download_era5,
    enrich_era5,
    era5_client,
    era5_humidity,
    era5_job_key,
    era5_module,
    joined_record,
    main,
    plan_era5_downloads,
    retrieve_era5_job,
    sha256,
    summarize_workout,
)
from tests.test_weather_enrichment import HOUR
from tests.workout_fixtures import sources

MODULE = "scripts.endomondo_process_dataset"


class ERA5Tests(unittest.TestCase):
    """Use local fixtures and mocked CDS requests, without live tokens."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "source.gz"
        self.cache = self.root / "cache"
        base = summarize_workout(joined_record(*sources()))
        self.rows = [base, {**base, "workout_id": 2, "longitude": 0.1}]
        with gzip.open(self.source, "wt", encoding="utf-8") as stream:
            for row in self.rows:
                stream.write(json.dumps(row) + "\n")
        self.source.with_suffix(".build.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "matched_workouts": 2,
                    "output_sha256": sha256(self.source),
                }
            )
        )

    def plan(self):
        with redirect_stdout(io.StringIO()):
            return plan_era5_downloads(self.source, self.cache)

    def test_plan_groups_workouts_and_requests_only_required_days(self):
        plan = self.plan()
        self.assertEqual(len(plan["jobs"]), 1)
        job = plan["jobs"][0]
        self.assertEqual(job["request"]["day"], ["13"])
        self.assertEqual(job["request"]["area"], [10, 0, 0, 10])
        self.assertEqual(len(job["request"]["time"]), 24)
        self.assertEqual(plan["source_sha256"], sha256(self.source))
        self.assertTrue((self.cache / "download-plan.json").exists())

    def test_tile_key_handles_midnight_poles_and_dateline(self):
        row = {
            **self.rows[0],
            "started_at_utc": "2014-05-31T23:40:00Z",
            "latitude": 90,
            "longitude": 180,
        }
        self.assertEqual(era5_job_key(row), ("2014-06", 17, 35))
        row.update(latitude=-90, longitude=-180)
        self.assertEqual(era5_job_key(row), ("2014-06", 0, 0))

    def test_credentials_error_does_not_request_or_print_a_token(self):
        with patch.dict("os.environ", {}, clear=True):
            with patch.object(Path, "home", return_value=self.root):
                with patch.object(Path, "is_file", return_value=False):
                    with self.assertRaisesRegex(RuntimeError, "credentials"):
                        era5_client()

    def test_plan_only_cli_does_not_require_credentials(self):
        with patch(
            "sys.argv",
            [
                "processor",
                "--era5-plan-only",
                "--output",
                str(self.source),
                "--era5-cache",
                str(self.cache),
            ],
        ):
            with patch(MODULE + ".era5_client") as client:
                with redirect_stdout(io.StringIO()):
                    main()
                client.assert_not_called()

    def test_checksum_cache_skip_and_corruption_detection(self):
        plan = self.plan()
        job = plan["jobs"][0]
        target = self.cache / job["filename"]
        target.write_bytes(b"fixture")
        target.with_suffix(".build.json").write_text(
            json.dumps(
                {
                    "dataset": ERA5_DATASET,
                    "request": job["request"],
                    "sha256": sha256(target),
                }
            )
        )
        with patch(MODULE + ".era5_client") as client:
            with redirect_stdout(io.StringIO()):
                download_era5(plan, self.cache)
            client.assert_not_called()
        target.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            cached_era5_file(job, self.cache)

    def test_http_429_retries_with_backoff_and_cleans_failed_downloads(self):
        class Limited(Exception):
            response = SimpleNamespace(status_code=429, headers={})

        plan = self.plan()
        client = MagicMock()
        client.retrieve.side_effect = Limited()
        with patch(MODULE + ".time.sleep") as sleep:
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(Limited):
                    retrieve_era5_job(client, plan["jobs"][0], self.cache)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list], [1, 2, 4, 8]
        )
        self.assertFalse(list(self.cache.glob(".combine-*")))
        self.assertFalse(list(self.cache.glob("*.nc")))

    def test_humidity_formula_and_missing_values(self):
        humidity = era5_humidity(293.15, 283.15)
        if humidity is None:
            self.fail("Expected humidity for valid temperatures")
        self.assertAlmostEqual(humidity, 52.5413, places=3)
        self.assertEqual(era5_humidity(273.15, 273.15), 100)
        self.assertEqual(era5_humidity(273.15, 274.15), 100)
        self.assertIsNone(era5_humidity(None, 273.15))

    @unittest.skipUnless(
        importlib.util.find_spec("netCDF4"),
        "Optional ERA5 decoder not installed",
    )
    def test_download_and_match_real_netcdf_preserves_workouts(self):
        client = MagicMock()

        def retrieve(_dataset, _request, target):
            with era5_module().Dataset(target, "w") as dataset:
                for name, values in (
                    ("valid_time", [HOUR]),
                    ("latitude", [0, 0.25]),
                    ("longitude", [0, 0.25]),
                ):
                    dataset.createDimension(name, len(values))
                    variable = dataset.createVariable(name, "f8", (name,))
                    variable[:] = values
                    if name == "valid_time":
                        variable.units = "seconds since 1970-01-01 00:00:00"
                for name, value in (("t2m", 293.15), ("d2m", 283.15)):
                    variable = dataset.createVariable(
                        name, "f4", ("valid_time", "latitude", "longitude")
                    )
                    variable.units = "K"
                    variable[:] = value

        client.retrieve.side_effect = retrieve
        output = self.root / "weather.gz"
        before = self.source.read_bytes()
        with patch(MODULE + ".era5_client", return_value=client):
            with redirect_stdout(io.StringIO()):
                report = enrich_era5(self.source, output, self.cache)
        self.assertEqual(client.retrieve.call_count, 1)
        self.assertEqual(report["status"], "weather_enriched")
        self.assertEqual(
            report["weather_definition"]["provider"], "Copernicus ERA5"
        )
        with gzip.open(output, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        for original, row in zip(self.rows, rows, strict=True):
            for key in original.keys() - {
                "temperature_c",
                "relative_humidity_pct",
            }:
                self.assertEqual(original[key], row[key])
            self.assertAlmostEqual(row["temperature_c"], 20, places=4)
            self.assertAlmostEqual(
                row["relative_humidity_pct"], 52.5413, places=3
            )
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(report["output_sha256"], sha256(output))
        self.assertFalse(list(self.cache.glob(".combine-*")))
