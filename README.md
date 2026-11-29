# PacePredict

PacePredict is a running pace estimator built around a regression model.

## Training data

Retained datasets live under `training-data/model-training/`:

- `raw/endomondoHR.json.gzip` and `raw/endomondoMeta.json.gzip` preserve the
  original unfiltered data locally. They are ignored by Git.
- `processed/final/planned-workouts.json.gz` contains **117,902 matched outdoor
  workouts** in the current summary schema, tracked through Git LFS.
- Its adjacent `planned-workouts.json.build.json` records counts, units,
  filtering, and checksums of the original raw inputs and output.

Run `git lfs pull` after cloning to download the tracked archive. Read one
strict JSON Lines object at a time:

```python
import gzip
import json

path = "training-data/model-training/processed/final/planned-workouts.json.gz"
with gzip.open(path, "rt", encoding="utf-8") as source:
    for line in source:
        workout = json.loads(line)
        heart_rate = workout["average_heart_rate_bpm"]
        distance = workout["distance_miles"]
        pace = workout["pace_min_per_mile"]
```

The integrated processor filters outdoor runs, joins HR and Meta by workout ID,
checks user IDs, and summarizes sensor arrays. Temperature and humidity remain
null until weather enrichment. Invalid measurements remain null.

Rebuild to a new filename without modifying the existing archive:

```console
python scripts/endomondo_process_dataset.py --summary-only --output training-data/model-training/processed/final/rebuilt-workouts.json.gz
```

See [processed data notes](training-data/model-training/processed/README.md) for
source counts and schema details, [raw source notes](training-data/model-training/raw/README.md)
for original datasets, and [test instructions](tests/README.md) for weather
and stratified splitting commands. Legacy validators target older schemas;
they do not validate the current summary schema.

## Complete processing locally

From the repository root, activate your Python 3.10+ environment and run:

```powershell
python -u scripts/endomondo_process_dataset.py
```

The default command performs the entire pipeline:

1. Read both original gzip archives, filter outdoor runs, join by workout ID,
   and create the summary. Reuse a checksum-verified summary if it exists.
2. Retrieve missing temperature and humidity from Open-Meteo at each workout's
   nearest UTC start hour. Cache successful responses for later runs.
3. Stratify by distance, total elevation gain/loss, temperature, and humidity.
   Write exactly 23,580 testing workouts and the remaining 94,322 to training.

Default paths under `training-data/model-training/`:

| Artifact | Path |
| --- | --- |
| Original HR input | `raw/endomondoHR.json.gzip` |
| Original Meta input | `raw/endomondoMeta.json.gzip` |
| Unsplit summary pool | `processed/final/planned-workouts.json.gz` |
| Weather-enriched pool | `processed/final/weather-workouts.json.gz` |
| Local response cache | `processed/weather-cache.sqlite` |
| Training partition | `processed/final/training-workouts.json.gz` |
| Testing partition | `testing/testing-workouts.json.gz` |

Every dataset has an adjacent build manifest. Train models only on the training
partition; the summary and enriched pools still contain testing workouts.
Raw files are preserved. Successful completed stages are verified before reuse.
Existing incompatible outputs are rejected instead of overwritten.

Status messages print immediately in the console, for example:

```text
[... UTC] Complete dataset pipeline started
[... UTC] Reusing verified summary | records=117902
[... UTC] Weather enrichment started | records=117902 http_budget=1000
[... UTC] Retrieving weather | http_attempts=25 budget=1000 cache_hits=0
[... UTC] Weather row progress | records=... http_attempts=... cache_hits=...
[... UTC] Next stage: stratified training/testing split | test_size=23580
[... UTC] COMPLETE: training/testing datasets published | training_records=94322 testing_records=23580
```

The final `COMPLETE` message appears only after the training/testing files are
published and verified on subsequent runs. A stopped download prints a
`STOPPED` message, exits with a failure code, and leaves successful responses
in the cache. Rerun the **same command** to resume without rebuilding the raw
summary or repeating successful requests. Do not delete the cache.

A run defaults to 1,000 HTTP attempts. Change it with
`--max-weather-requests 9000`; `0` is cache-only. A persistent local guard also
caps attempts at 9,000 per rolling 24 hours for the same cache; wait before
resuming when that limit is reached. Attempts include retries and failed
network requests. Keep using the same cache so its request history is retained.
Other applications or cache files can share the provider's IP-based quota.

The current data needs approximately **112,459 distinct location/day
requests**. The [free Open-Meteo API](https://open-meteo.com/en/terms) is for
non-commercial use and permits fewer than 10,000 calls/day, 5,000/hour, and
600/minute. Full retrieval therefore requires multiple days; this script does
not bypass quotas or imply that a budget-limited run completed the dataset.
HTTP 429/5xx and transient network failures use exponential backoff and
`Retry-After`. Persistent errors stop with a console explanation.

Missing provider data remains null. If enrichment finishes but missing weather
prevents splitting, inspect the weather manifest first. To explicitly include
missing-weather strata, rerun with `--allow-missing-weather`. This never
fabricates temperature or humidity. Measured average heart rate is a
retrospective input; it is unavailable before a planned run.

Use `--summary-only` to skip enrichment and splitting, `--weather-input PATH`
for weather only, or `--split-input PATH` for splitting only. Run
`python scripts/endomondo_process_dataset.py --help` for path overrides.

## Validation and tests

Run fixture tests without downloading or modifying real datasets:

```console
python -B -m unittest discover -s tests -v
```

Static-analysis tools and CI instructions are documented in [tests/README.md](tests/README.md).
