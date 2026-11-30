"""Check that the default command prepares data and pauses without network."""

import gzip
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.endomondo_process_dataset import main, verified_summary
from tests.workout_fixtures import sources

MODULE = "scripts.endomondo_process_dataset"


class CompletePipelineTests(unittest.TestCase):
    """Protect manual download pacing and reject deprecated provider flags."""

    def test_default_builds_and_reuses_summary_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hr_path, meta_path = root / "hr.gz", root / "meta.gz"
            for path, row in zip((hr_path, meta_path), sources(), strict=True):
                with gzip.open(path, "wt", encoding="utf-8") as stream:
                    stream.write(repr(row) + "\n")
            output = root / "summary.gz"
            args = [
                "processor",
                "--hr",
                str(hr_path),
                "--meta",
                str(meta_path),
                "--output",
                str(output),
            ]
            console = io.StringIO()
            with patch("sys.argv", args), redirect_stdout(console):
                with patch(MODULE + ".urlopen") as network:
                    main()
                    main()
            network.assert_not_called()
            self.assertEqual(verified_summary(output)["matched_workouts"], 1)
            self.assertIn("PAUSED", console.getvalue())
            self.assertIn("Reusing verified summary", console.getvalue())

    def test_deprecated_download_flags_are_rejected(self):
        for flag in (
            "--download-era5-only",
            "--era5-plan-only",
            "--weather-provider",
            "--max-weather-requests",
        ):
            with (
                self.subTest(flag=flag),
                patch("sys.argv", ["processor", flag]),
            ):
                with patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        main()
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
