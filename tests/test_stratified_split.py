"""Verify exact proportional splits without losing or duplicating workouts."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from scripts.endomondo_process_dataset import (
    allocate_strata,
    joined_record,
    sha256,
    split_dataset,
    summarize_workout,
    workout_stratum,
)
from tests.workout_fixtures import sources


class StratifiedSplitTests(unittest.TestCase):
    """Cover bin boundaries, allocation, determinism, and source safety."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "source.gz"
        self.training = self.root / "train.gz"
        self.testing = self.root / "testing/test.gz"
        base = summarize_workout(joined_record(*sources()))
        self.rows = [
            {
                **base,
                "workout_id": i,
                "distance_miles": 2 if i < 7 else 8,
                "temperature_c": 15,
                "relative_humidity_pct": 70,
            }
            for i in range(11)
        ]
        self.write_source()

    def write_source(self):
        with gzip.open(self.source, "wt", encoding="utf-8") as stream:
            for row in self.rows:
                stream.write(json.dumps(row) + "\n")
        self.source.with_suffix(".build.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "output_sha256": sha256(self.source),
                    "matched_workouts": len(self.rows),
                }
            )
        )

    @staticmethod
    def read(path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    def test_bins_include_boundaries_and_missing_values(self):
        row = {
            **self.rows[0],
            "distance_miles": 3,
            "elevation_gain_m": 100,
            "elevation_loss_m": 100,
            "temperature_c": 20,
            "relative_humidity_pct": 80,
            "average_heart_rate_bpm": 160,
        }
        self.assertEqual(workout_stratum(row), (1, 1, 1, 3, 3, 3))
        row.update(temperature_c=None, relative_humidity_pct=101)
        self.assertEqual(workout_stratum(row)[3:5], (-1, -1))

    def test_elevation_directions_and_heart_rate_form_separate_strata(self):
        uphill = {
            **self.rows[0],
            "elevation_gain_m": 250,
            "elevation_loss_m": 20,
            "average_heart_rate_bpm": 130,
        }
        downhill = {**uphill, "elevation_gain_m": 20, "elevation_loss_m": 250}
        self.assertNotEqual(workout_stratum(uphill), workout_stratum(downhill))
        self.assertNotEqual(
            workout_stratum(uphill),
            workout_stratum({**uphill, "average_heart_rate_bpm": 170}),
        )

    def test_missing_heart_rate_or_elevation_keeps_rows_without_weather_error(
        self,
    ):
        self.rows[0].update(average_heart_rate_bpm=None, elevation_loss_m=None)
        self.write_source()
        split_dataset(self.source, self.training, self.testing, test_size=4)
        self.assertEqual(
            len(self.read(self.training)) + len(self.read(self.testing)), 11
        )
        self.assertEqual(workout_stratum(self.rows[0])[2], -1)
        self.assertEqual(workout_stratum(self.rows[0])[5], -1)

    def test_largest_remainders_exact_and_bounded(self):
        groups: dict[tuple[int, ...], list[int]] = {
            (i,): list(range(size)) for i, size in enumerate((7, 4, 1))
        }
        quotas = allocate_strata(groups, 5, 42)
        self.assertEqual(sum(quotas.values()), 5)
        for key, quota in quotas.items():
            self.assertLess(abs(quota - len(groups[key]) * 5 / 12), 1)
        for size in (0, 12, 13):
            with self.assertRaises(ValueError):
                allocate_strata(groups, size, 42)

    def test_partition_identity_counts_and_source_preservation(self):
        before = self.source.read_bytes()
        report = split_dataset(
            self.source, self.training, self.testing, test_size=4
        )
        train, test = self.read(self.training), self.read(self.testing)
        self.assertEqual((len(train), len(test)), (7, 4))
        self.assertFalse(
            {r["workout_id"] for r in train} & {r["workout_id"] for r in test}
        )
        self.assertEqual(
            sorted(train + test, key=lambda row: row["workout_id"]), self.rows
        )
        self.assertEqual(sum(s["testing"] for s in report["strata"]), 4)
        manifest = json.loads(
            self.testing.with_suffix(".build.json").read_text()
        )
        self.assertEqual(manifest["output_sha256"], sha256(self.testing))
        self.assertEqual(before, self.source.read_bytes())

    def test_seeded_membership_independent_of_source_order(self):
        split_dataset(self.source, self.training, self.testing, test_size=4)
        first = {row["workout_id"] for row in self.read(self.testing)}
        self.rows.reverse()
        self.write_source()
        other = self.root / "other-test.gz"
        split_dataset(
            self.source, self.root / "other-train.gz", other, test_size=4
        )
        self.assertEqual(
            first, {row["workout_id"] for row in self.read(other)}
        )

    def test_missing_weather_requires_explicit_policy(self):
        self.rows[0]["temperature_c"] = None
        self.write_source()
        with self.assertRaisesRegex(ValueError, "Weather missing"):
            split_dataset(
                self.source, self.training, self.testing, test_size=4
            )
        self.assertFalse(self.training.exists())
        split_dataset(
            self.source,
            self.training,
            self.testing,
            test_size=4,
            allow_missing_weather=True,
        )
        self.assertEqual(len(self.read(self.testing)), 4)

    def test_duplicates_and_existing_output_rejected(self):
        self.rows[0]["workout_id"] = self.rows[1]["workout_id"]
        self.write_source()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            split_dataset(
                self.source, self.training, self.testing, test_size=4
            )
        self.training.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            split_dataset(
                self.source, self.training, self.testing, test_size=4
            )
        self.assertEqual(self.training.read_bytes(), b"existing")
