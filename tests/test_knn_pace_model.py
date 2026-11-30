"""Exercise KNN preprocessing, internal validation, and CLI persistence."""

import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.endomondo_process_dataset import (
    joined_record,
    sha256,
    summarize_workout,
)
from scripts.models.knn_data_validation import (
    FEATURES,
    feature_vector,
    load_training,
)
from scripts.models.knn_internal_validation import validate_knn
from scripts.models.knn_pace_model import (
    evaluate_knn,
    fit_knn,
    main,
    make_pipeline,
    predict_pace,
)
from tests.workout_fixtures import sources


class KnnPaceTests(unittest.TestCase):
    """Use synthetic workouts only; never load reserved testing data."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "training.gz"
        self.output = self.root / "model"
        base = summarize_workout(joined_record(*sources()))
        self.rows = [
            {
                **base,
                "workout_id": i,
                "distance_miles": 1 + i / 5,
                "elevation_gain_m": i * 10,
                "elevation_loss_m": i * 8,
                "average_heart_rate_bpm": None if i % 3 == 0 else 130 + i,
                "temperature_c": 15 + i % 5,
                "relative_humidity_pct": 50 + i / 2,
                "pace_min_per_mile": 6 + i / 10,
            }
            for i in range(40)
        ]
        self.write_source()

    def write_source(self, partition="training"):
        with gzip.open(self.source, "wt", encoding="utf-8") as stream:
            for row in self.rows:
                stream.write(json.dumps(row) + "\n")
        self.source.with_suffix(".build.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "partition": partition,
                    "matched_workouts": len(self.rows),
                    "output_sha256": sha256(self.source),
                }
            )
        )

    def test_internal_validation_uses_only_training_subset(self):
        report = validate_knn(self.source, candidates=(1, 3))
        self.assertEqual(report["fitting_records"], 32)
        self.assertEqual(report["validation_records"], 8)
        self.assertFalse(report["reserved_testing_evaluated"])
        self.assertIn(report["selected_neighbors"], (1, 3))
        self.assertFalse(self.output.exists())
        self.write_source(partition="testing")
        with self.assertRaisesRegex(ValueError, "training partition"):
            validate_knn(self.source, candidates=(1,))

    def test_feature_selection_excludes_label_ids_and_coordinates(self):
        before = feature_vector(self.rows[1])
        row = {
            **self.rows[1],
            "user_id": 999,
            "latitude": -80,
            "longitude": 179,
            "pace_min_per_mile": 999,
        }
        self.assertEqual(before, feature_vector(row))
        self.assertEqual(len(before), len(FEATURES))
        self.assertTrue(np.isnan(feature_vector({})[0]))

    def test_distance_weights_have_expected_numeric_result(self):
        rows = [{**self.rows[1], "distance_miles": d} for d in [1, 3]]
        x = np.asarray([feature_vector(row) for row in rows])
        pipeline = make_pipeline(2).fit(x, [6, 10])
        query = np.asarray(
            [feature_vector({**rows[0], "distance_miles": 1.5})]
        )
        self.assertAlmostEqual(float(pipeline.predict(query)[0]), 7)

    def test_prediction_does_not_refit_preprocessing_and_flags_new_missingness(
        self,
    ):
        x = np.asarray([feature_vector(row) for row in self.rows])
        model = make_pipeline(3).fit(x, np.arange(len(x)) + 5)
        numeric = model.named_steps["preprocess"].transformer_list[0][1]
        medians = numeric.named_steps["impute"].statistics_.copy()
        means = numeric.named_steps["scale"].mean_.copy()
        query = np.asarray(
            [
                feature_vector(
                    {
                        **self.rows[1],
                        "distance_miles": 999,
                        "temperature_c": None,
                    }
                )
            ]
        )
        transformed = model.named_steps["preprocess"].transform(query)
        self.assertEqual(transformed.shape, (1, 12))
        self.assertEqual(
            transformed[0, 6 + FEATURES.index("temperature_c")], 1
        )
        self.assertTrue(np.isfinite(model.predict(query)).all())
        np.testing.assert_array_equal(
            medians, numeric.named_steps["impute"].statistics_
        )
        np.testing.assert_array_equal(
            means, numeric.named_steps["scale"].mean_
        )

    def test_label_filter_and_partition_guard(self):
        self.rows.extend(
            [
                {
                    **self.rows[0],
                    "workout_id": 100 + i,
                    "pace_min_per_mile": pace,
                }
                for i, pace in enumerate([None, 0, 100000])
            ]
        )
        self.write_source()
        x, y, report = load_training(self.source)
        self.assertEqual(
            (len(x), len(y), report["excluded_target"]), (40, 40, 3)
        )
        self.write_source(partition="testing")
        with self.assertRaisesRegex(ValueError, "training partition"):
            load_training(self.source)

    def test_training_persistence_and_no_overwrite(self):
        with redirect_stdout(io.StringIO()):
            report = fit_knn(self.source, self.output, neighbors=3)
        self.assertFalse(report["validation"]["reserved_testing_evaluated"])
        self.assertEqual(report["data"]["used_records"], 40)
        self.assertEqual(report["validation"]["fitting_records"], 40)
        self.assertEqual(report["validation"]["validation_records"], 0)
        self.assertEqual(
            sha256(self.output / "model.joblib"), report["model_sha256"]
        )
        prediction = predict_pace(self.output / "model.joblib", self.rows[1])
        self.assertGreater(prediction, 0)
        self.assertLess(prediction, 60)
        with self.assertRaisesRegex(ValueError, "new output"):
            fit_knn(self.source, self.output, neighbors=3)
        with self.assertRaisesRegex(ValueError, "positive distance"):
            predict_pace(self.output / "model.joblib", {"distance_miles": 0})

    def test_train_and_predict_cli_smoke(self):
        args = [
            "knn",
            "train",
            "--training",
            str(self.source),
            "--output",
            str(self.output),
            "--neighbors",
            "3",
        ]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()):
            main()
        feature_file = self.root / "input.json"
        feature_file.write_text(json.dumps(self.rows[1]))
        output = io.StringIO()
        with (
            patch(
                "sys.argv",
                [
                    "knn",
                    "predict",
                    "--model",
                    str(self.output / "model.joblib"),
                    "--input",
                    str(feature_file),
                ],
            ),
            redirect_stdout(output),
        ):
            main()
        self.assertGreater(
            json.loads(output.getvalue())["pace_min_per_mile"], 0
        )

    def test_invalid_neighbor_count_and_tampered_source_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            make_pipeline(0)
        with self.assertRaisesRegex(ValueError, "training size"):
            fit_knn(self.source, self.output, neighbors=1000)
        with self.source.open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum/schema"):
            load_training(self.source)

    def test_testing_uses_frozen_model_and_disjoint_allocated_partition(self):
        with redirect_stdout(io.StringIO()):
            fit_knn(self.source, self.output, neighbors=3)
        testing = self.root / "testing.gz"
        with gzip.open(testing, "wt", encoding="utf-8") as stream:
            for i, row in enumerate(self.rows):
                stream.write(json.dumps({**row, "workout_id": 100 + i}) + "\n")
        testing.with_suffix(".build.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "partition": "testing",
                    "matched_workouts": 40,
                    "output_sha256": sha256(testing),
                }
            )
        )
        digest = sha256(self.output / "model.joblib")
        with patch(
            "sklearn.pipeline.Pipeline.fit",
            side_effect=AssertionError("Refit during testing"),
        ):
            report = evaluate_knn(self.output, self.source, testing)
        self.assertEqual(report["data"]["used_records"], 40)
        self.assertFalse(report["preprocessing_refitted"])
        self.assertEqual(sha256(self.output / "model.joblib"), digest)
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate_knn(self.output, self.source, self.source)


if __name__ == "__main__":
    unittest.main()
