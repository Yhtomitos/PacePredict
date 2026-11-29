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
python -m pip install -r tests/tooling/requirements-era5.txt
python -u scripts/endomondo_process_dataset.py
```

Before downloading, register with the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/how-to-api),
configure your personal API token in your home directory's `.cdsapirc`, and
manually accept the licence on the [ERA5 single-level dataset](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download).
Use the configuration shown by your account; never commit the token.
Downloads cannot start until these provider requirements are complete.

To inspect the requests or download the files separately:

```powershell
python -u scripts/endomondo_process_dataset.py --era5-plan-only
python -u scripts/endomondo_process_dataset.py --download-era5-only
```

The current pool requires 2,602 regional/monthly requests spanning 110 months
from 1999 to 2016. Estimated uncompressed variable values occupy 9.24 GiB;
allow additional space for file overhead, manifests, and temporary downloads.
Only occupied 10-degree regions and required days are requested. CDS queue
times vary, so this is not a guaranteed completion-time improvement.
Files, checksums, request parameters, and the download plan are retained in the
ignored `processed/era5-cache/` directory. Reruns verify and reuse completed files.
Use `--era5-cache PATH` to relocate this cache. Local matching uses the nearest
0.25-degree grid point and nearest UTC start hour. Temperature is converted from
Kelvin; relative humidity is derived from temperature and dew point using the
Magnus equation. No elevation downscaling is applied. Preserve the manifest's
Copernicus attribution when sharing derived data.

The default command performs the entire pipeline:

1. Read both original gzip archives, filter outdoor runs, join by workout ID,
   and create the summary. Reuse a checksum-verified summary if it exists.
2. Download required ERA5 blocks from Copernicus, then fill missing temperature
   and humidity locally at each workout's nearest UTC start hour.
3. Stratify by distance, total elevation gain/loss, temperature, and humidity.
   Write exactly 23,580 testing workouts and the remaining 94,322 to training.

Default paths under `training-data/model-training/`:

| Artifact | Path |
| --- | --- |
| Original HR input | `raw/endomondoHR.json.gzip` |
| Original Meta input | `raw/endomondoMeta.json.gzip` |
| Unsplit summary pool | `processed/final/planned-workouts.json.gz` |
| Weather-enriched pool | `processed/final/weather-workouts.json.gz` |
| ERA5 download cache | `processed/era5-cache/` |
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
[... UTC] ERA5 download plan ready | files=2602 estimated_value_gib=9.24 missing_metadata=0
[... UTC] ERA5 download queued/downloading | file=1 total=2602
[... UTC] ERA5 download complete | file=1 total=2602
[... UTC] Next stage: stratified training/testing split | test_size=23580
[... UTC] COMPLETE: training/testing datasets published | training_records=94322 testing_records=23580
```

The final `COMPLETE` message appears only after the training/testing files are
published and verified on subsequent runs. A stopped download prints a
`STOPPED` message, exits with a failure code, and leaves successful responses
in the cache. Rerun the **same command** to resume without rebuilding the raw
summary or repeating successful requests. Do not delete the cache.

The optional `--weather-provider open-meteo` fallback uses the existing SQLite
cache at `processed/weather-cache.sqlite`. The following budgets apply only to
that fallback, not to direct CDS downloads. A fallback run defaults to 1,000 HTTP attempts. Change it with
`--max-weather-requests 9000`; `0` is cache-only. A persistent local guard also
caps attempts at 9,000 per rolling 24 hours for the same cache; wait before
resuming when that limit is reached. Attempts include retries and failed
network requests. Keep using the same cache so its request history is retained.
Other applications or cache files can share the provider's IP-based quota.

With the Open-Meteo fallback, the current data needs approximately **112,459 distinct location/day
requests**. The [free Open-Meteo API](https://open-meteo.com/en/terms) is for
non-commercial use and permits fewer than 10,000 calls/day, 5,000/hour, and
600/minute. Full retrieval therefore requires multiple days; this script does
not bypass quotas or imply that a budget-limited run completed the dataset.
HTTP 429/5xx and transient network failures use exponential backoff and
`Retry-After`. Persistent errors stop with a console explanation.

Direct ERA5 downloads also retry rate limits and server errors with exponential
backoff and `Retry-After`. Authentication and licence failures stop immediately.
Existing enriched outputs from another provider are rejected; select a new
`--weather-output` path when switching providers.

Missing provider data remains null. If enrichment finishes but missing weather
prevents splitting, inspect the weather manifest first. To explicitly include
missing-weather strata, rerun with `--allow-missing-weather`. This never
fabricates temperature or humidity. Measured average heart rate is a
retrospective input; it is unavailable before a planned run.

Use `--summary-only` to skip enrichment and splitting, `--weather-input PATH`
for weather only, or `--split-input PATH` for splitting only. Run
`python scripts/endomondo_process_dataset.py --help` for path overrides.

## Validation and tests

### Direct cloud ERA5 benchmark

For download-by-download processing with minimal retained storage, run:

```powershell
python -u scripts/endomondo_process_dataset.py --cloud-step
```

Install the cloud benchmark dependencies below first (Python 3.11+).
Each invocation downloads **exactly one weather field**, extracts all required
workout grid points for that hour, commits scalar Kelvin values and object
checksums to `processed/era5-cache/cloud-scalars.sqlite`, and exits with a
`PAUSED` message. No global weather chunks are saved to disk. Temperature and
dew point are separate downloads; both are needed to derive relative humidity.
There are 56,510 field objects for the current pool's 28,255 hours. Rerun the
same command only when ready for the next download. A failed extraction does
not advance progress, and a cache bound to another source is rejected.
Small coordinate/metadata objects are checked on the first successful step.
The summary remains unchanged during retrieval; this mode accumulates the
compact scalar cache for subsequent enrichment rather than publishing a
partially filled training dataset. Interactive pauses add to the estimated
uninterrupted retrieval time. Stop any older CDS downloader separately before
using this mode if you do not want it to keep downloading regional files.

Before changing weather providers, a bounded experiment can read Google's
[ARCO-ERA5 public store](https://github.com/google-research/arco-era5) directly,
avoiding CDS extraction queues. This experiment never modifies the datasets
or changes the default pipeline. It requires Python 3.11+:

```powershell
python -m pip install -r tests/tooling/requirements-cloud-benchmark.txt
python -u tests/benchmark_cloud_era5.py --samples 32
```

The script verifies real coordinate orientation, dimensions, Kelvin units,
and the time epoch, then selects workouts across year/geographic-tile groups.
It uses four download workers, retries rate limits with exponential backoff,
and reports elapsed time, transferred field bytes, and missing values.
Chunks and the local report are cached under `processed/era5-cache/cloud-benchmark/`.
Reruns with cached chunks measure warm-cache performance and must not be used
to estimate fresh-download time. Byte counts exclude HTTP/metadata overhead.

The [recorded cold benchmark](tests/benchmarks/cloud-era5.json) on 2026-11-29
matched all 32 samples in 7.25 seconds, transferring 150,465,495 bytes
(143.5 MiB). The full pool requires 28,255 unique hours. Linear extrapolation
suggests about 1.8 hours and 124 GiB transferred, with substantial uncertainty
from the small sample, bandwidth, and server load. Each field chunk contains
the entire globe for one hour, so transfer is much larger than the final
workout table. A comparison with one existing CDS point differed by less than
0.001 Celsius and 0.003 humidity percentage points; this is a spot check,
not validation of every workout. Direct cloud ERA5 is therefore the preferred
next implementation candidate; the full cloud enrichment is not yet wired
into the production pipeline.

Run fixture tests without downloading or modifying real datasets:

```console
python -B -m unittest discover -s tests -v
```

Static-analysis tools and CI instructions are documented in [tests/README.md](tests/README.md).
