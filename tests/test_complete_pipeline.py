"""Exercise the default complete command using local data and mocked HTTP."""

import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.endomondo_process_dataset import main, verified_summary
from tests.test_weather_enrichment import payload
from tests.workout_fixtures import sources

MODULE = "scripts.endomondo_process_dataset"


class CompletePipelineTests(unittest.TestCase):
    """Verify one command completes all stages and resumes interrupted runs."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.hr, self.meta = self.root / "hr.gz", self.root / "meta.gz"
        hr, meta = sources()
        for path, rows in (
            (self.hr, [hr, {**hr, "id": 2, "latitude": [1, 1, 1]}]),
            (self.meta, [meta, {**meta, "id": 2}]),
        ):
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(repr(row) + "\n")
        self.summary = self.root / "summary.gz"
        self.weather = self.root / "weather.gz"
        self.training = self.root / "training.gz"
        self.testing = self.root / "testing.gz"
        self.args = [
            "processor",
            "--weather-provider",
            "open-meteo",
            "--hr",
            str(self.hr),
            "--meta",
            str(self.meta),
            "--output",
            str(self.summary),
            "--weather-output",
            str(self.weather),
            "--weather-cache",
            str(self.root / "cache.sqlite"),
            "--training-output",
            str(self.training),
            "--testing-output",
            str(self.testing),
            "--test-size",
            "1",
        ]
        self.response = MagicMock()
        self.response.__enter__.return_value.read.return_value = json.dumps(
            payload()
        ).encode()

    def test_complete_pipeline_and_verified_rerun(self):
        console = io.StringIO()
        with patch("sys.argv", self.args), redirect_stdout(console):
            with patch(
                MODULE + ".urlopen", return_value=self.response
            ) as opening:
                with patch(MODULE + ".time.sleep"):
                    main()
                    main()
        self.assertEqual(opening.call_count, 2)
        for path in (self.training, self.testing):
            self.assertEqual(verified_summary(path)["matched_workouts"], 1)
        text = console.getvalue()
        self.assertIn("Stage 1", text)
        self.assertIn("Weather enrichment started", text)
        self.assertIn("COMPLETE", text)
        self.assertIn("Reusing verified training/testing", text)

    def test_budget_pause_does_not_claim_completion_and_can_resume(self):
        console = io.StringIO()
        with patch("sys.argv", self.args + ["--max-weather-requests", "1"]):
            with patch(MODULE + ".urlopen", return_value=self.response):
                with redirect_stdout(console):
                    with self.assertRaisesRegex(RuntimeError, "budget"):
                        main()
                    self.assertNotIn("COMPLETE:", console.getvalue())
                    self.assertFalse(self.testing.exists())
                    main()
        self.assertEqual(verified_summary(self.testing)["matched_workouts"], 1)
        self.assertIn("Reusing verified summary", console.getvalue())
