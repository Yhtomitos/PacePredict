"""Test Open-Meteo enrichment without network traffic or real datasets."""

import copy
import gzip
import json
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timezone
from email.message import Message
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from scripts.endomondo_process_dataset import (
    WeatherClient,
    enrich_weather,
    fill_weather,
    joined_record,
    main,
    retry_delay,
    sha256,
    summarize_workout,
    validate_weather,
    weather_request,
)
from tests.workout_fixtures import sources

MODULE = "scripts.endomondo_process_dataset"
HOUR = int(datetime(2014, 5, 13, 17, tzinfo=timezone.utc).timestamp())


def payload():
    """Return a minimal valid hourly API response with explicit units."""
    return {
        "hourly": {
            "time": [HOUR],
            "temperature_2m": [18.5],
            "relative_humidity_2m": [63],
        },
        "hourly_units": {"temperature_2m": "°C", "relative_humidity_2m": "%"},
    }


class WeatherTests(unittest.TestCase):
    """Cover matching, caching, retries, and safe archive publication."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.connection = sqlite3.connect(":memory:")
        self.addCleanup(self.connection.close)
        self.client = WeatherClient(self.connection)
        hr, meta = sources()
        self.row = summarize_workout(joined_record(hr, meta))
        self.source = self.root / "summary.gz"
        with gzip.open(self.source, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(self.row) + "\n")
        self.source.with_suffix(".build.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "matched_workouts": 1,
                    "output_sha256": sha256(self.source),
                }
            )
        )

    def test_matching_handles_midnight_ties_and_offsets(self):
        for start in ("2014-05-13T23:30:00Z", "2014-05-14T01:30:00+02:00"):
            request = weather_request({**self.row, "started_at_utc": start})
            self.assertIsNotNone(request)
            if request is None:
                self.fail("Expected valid request")
            params, hour = request
            self.assertEqual(params["start_date"], "2014-05-14")
            self.assertEqual(hour % 86400, 0)
            self.assertEqual(params["models"], "era5")

    def test_invalid_metadata_skips_without_network(self):
        for changes in (
            {"latitude": 91},
            {"longitude": None},
            {"started_at_utc": "2014-05-13T17:00:00"},
            {"started_at_utc": "bad"},
        ):
            with self.subTest(changes=changes):
                self.assertIsNone(weather_request({**self.row, **changes}))
        with patch.object(self.client, "lookup") as lookup:
            row = {**self.row, "latitude": None}
            self.assertEqual(
                fill_weather(row, self.client), "missing_location_or_time"
            )
            lookup.assert_not_called()

    def test_fill_preserves_existing_values_and_accepts_zero(self):
        row = {**self.row, "temperature_c": 0}
        with patch.object(self.client, "lookup", return_value=payload()):
            fill_weather(row, self.client)
        self.assertEqual(row["temperature_c"], 0)
        self.assertEqual(row["relative_humidity_pct"], 63)
        with patch.object(self.client, "lookup") as lookup:
            self.assertEqual(
                fill_weather(row, self.client), "already_complete"
            )
            lookup.assert_not_called()

    def test_unavailable_hour_nulls_and_invalid_humidity_remain_missing(self):
        for times, temperature, humidity in (
            ([HOUR], None, 101),
            ([], [], []),
        ):
            data = payload()
            data["hourly"].update(
                time=times,
                temperature_2m=[temperature],
                relative_humidity_2m=[humidity],
            )
            row = self.row.copy()
            with patch.object(self.client, "lookup", return_value=data):
                fill_weather(row, self.client)
            self.assertIsNone(row["temperature_c"])
            self.assertIsNone(row["relative_humidity_pct"])

    def test_cache_reuses_successes_and_keeps_provenance(self):
        request = weather_request(self.row)
        if request is None:
            self.fail("Expected valid request")
        params, _ = request
        with patch.object(
            self.client, "fetch", return_value=payload()
        ) as fetch:
            self.client.lookup(params)
            WeatherClient(self.connection, 0).lookup(params)
            fetch.assert_called_once()
        key, _, retrieved = self.connection.execute(
            "SELECT * FROM weather"
        ).fetchone()
        self.assertEqual(json.loads(key), params)
        self.assertTrue(retrieved)

    def test_429_backoff_then_success(self):
        headers = Message()
        headers["Retry-After"] = "3"
        error = HTTPError(
            "https://example.invalid", 429, "limited", headers, None
        )
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            payload()
        ).encode()
        with patch(
            MODULE + ".urlopen", side_effect=[error, error, response]
        ) as opening:
            with patch(MODULE + ".time.sleep") as sleep:
                self.client.fetch({})
        self.assertEqual(opening.call_count, 3)
        self.assertGreaterEqual(
            sum(call.args[0] for call in sleep.call_args_list), 6
        )

    def test_exponential_backoff_without_retry_header(self):
        error = HTTPError(
            "https://example.invalid", 429, "limited", Message(), None
        )
        self.assertEqual(
            [retry_delay(error, n) for n in range(5)], [1, 2, 4, 8, 16]
        )

    def test_permanent_http_error_is_not_retried(self):
        error = HTTPError(
            "https://example.invalid", 400, "bad", Message(), None
        )
        with patch(MODULE + ".urlopen", side_effect=error) as opening:
            with self.assertRaises(HTTPError):
                self.client.fetch({})
        self.assertEqual(opening.call_count, 1)

    def test_budget_stops_before_network(self):
        client = WeatherClient(self.connection, 0)
        with patch(MODULE + ".urlopen") as opening:
            with self.assertRaisesRegex(RuntimeError, "budget"):
                client.fetch({})
            opening.assert_not_called()

    def test_daily_attempt_guard_persists_across_clients(self):
        self.connection.executemany(
            "INSERT INTO weather_attempts VALUES (?)", [(time.time(),)] * 9000
        )
        self.connection.commit()
        client = WeatherClient(self.connection)
        with patch(MODULE + ".urlopen") as opening:
            with self.assertRaisesRegex(RuntimeError, "24-hour"):
                client.fetch({})
            opening.assert_not_called()

    def test_response_validation(self):
        for changes in (
            {"error": True},
            {"hourly": {}},
            {"hourly_units": {"temperature_2m": "°F"}},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    validate_weather({**payload(), **changes})
        data = copy.deepcopy(payload())
        data["hourly"]["time"] = [HOUR, HOUR]
        with self.assertRaises(ValueError):
            validate_weather(data)

    def test_archive_enrichment_preserves_source_schema_and_count(self):
        before = self.source.read_bytes()
        output = self.root / "weather.gz"
        with patch(MODULE + ".WeatherClient.fetch", return_value=payload()):
            report = enrich_weather(
                self.source, output, self.root / "cache.sqlite"
            )
        with gzip.open(output, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        self.assertEqual(
            rows,
            [{**self.row, "temperature_c": 18.5, "relative_humidity_pct": 63}],
        )
        self.assertEqual(report["status"], "weather_enriched")
        self.assertEqual(report["output_sha256"], sha256(output))
        self.assertEqual(self.source.read_bytes(), before)
        self.assertFalse(list(self.root.glob(".combine-*")))

    def test_failure_preserves_sources_and_does_not_publish(self):
        output = self.root / "weather.gz"
        with self.assertRaises(RuntimeError):
            enrich_weather(
                self.source, output, self.root / "cache.sqlite", max_requests=0
            )
        self.assertFalse(output.exists())
        self.assertFalse(output.with_suffix(".build.json").exists())
        self.assertFalse(list(self.root.glob(".combine-*")))
        with self.assertRaises(ValueError):
            enrich_weather(
                self.source, self.source, self.root / "cache.sqlite"
            )

    def test_partial_weather_is_reported(self):
        data = payload()
        data["hourly"]["relative_humidity_2m"] = [None]
        with patch(MODULE + ".WeatherClient.fetch", return_value=data):
            report = enrich_weather(
                self.source,
                self.root / "partial.gz",
                self.root / "cache.sqlite",
            )
        self.assertEqual(report["status"], "weather_partial")
        self.assertEqual(
            report["weather_definition"]["counts"]["missing_humidity"], 1
        )

    def test_cli_routes_weather_mode(self):
        with patch(
            "sys.argv",
            [
                "processor",
                "--weather-provider",
                "open-meteo",
                "--weather-input",
                "source.gz",
                "--output",
                "weather.gz",
            ],
        ):
            with patch(MODULE + ".enrich_weather") as enrich:
                main()
        self.assertEqual(enrich.call_args.args[0], Path("source.gz"))
        self.assertEqual(enrich.call_args.args[1], Path("weather.gz"))

    def test_budget_interruption_resumes_from_durable_cache(self):
        rows = [self.row, {**self.row, "workout_id": 2, "latitude": 1}]
        with gzip.open(self.source, "wt", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        manifest = self.source.with_suffix(".build.json")
        report = json.loads(manifest.read_text())
        report.update(matched_workouts=2, output_sha256=sha256(self.source))
        manifest.write_text(json.dumps(report))
        output, cache = self.root / "weather.gz", self.root / "cache.sqlite"
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            payload()
        ).encode()
        with patch(MODULE + ".urlopen", return_value=response) as opening:
            with self.assertRaisesRegex(RuntimeError, "budget"):
                enrich_weather(self.source, output, cache, max_requests=1)
            self.assertFalse(output.exists())
            report = enrich_weather(self.source, output, cache, max_requests=1)
        self.assertEqual(opening.call_count, 2)
        self.assertEqual(report["weather_definition"]["cache_hits"], 1)
        self.assertEqual(report["weather_definition"]["counts"]["records"], 2)
