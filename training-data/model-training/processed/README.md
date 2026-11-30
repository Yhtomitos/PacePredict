# Processed training data

## Retained dataset

`final/planned-workouts.json.gz` contains **117,902 matched outdoor workouts**
in schema version 3. It was rebuilt from the original gzip archives using the
integrated processor. All rows were compared with the previous summary and
match exactly. The current compressed archive is 7,394,806 bytes.
`final/planned-workouts.json.build.json` records source/output checksums,
counts, filtering, units, and missing-value policy.

The raw archives contain 253,020 HR and 962,190 Meta records. Filtering selects
117,902 HR and 347,558 Meta outdoor runs (`sport == "run"`). All selected HR
workouts match; 229,656 Meta-only runs are excluded by the inner join.
Treadmill runs are excluded. Original raw archives remain unchanged.

Each decompressed JSON line contains `workout_id`, `user_id`, `started_at_utc`,
`distance_miles`, `latitude`, `longitude`, `elevation_gain_m`,
`elevation_loss_m`, `average_heart_rate_bpm`, `temperature_c`,
`relative_humidity_pct`, and target `pace_min_per_mile`.
Coordinates are the first valid paired coordinates; heart rate is time-weighted.
Invalid/missing measurements remain null. Temperature and humidity are still
null pending enrichment. This rebuild did not create training/test partitions.
The unsplit dataset is a source pool; use only the training partition after
splitting for model fitting.

Superseded filtered source archives, the version-2 joined archive, and the older
reduced dataset are no longer retained in the working folder. Git/LFS history
and remote objects are separate from working-file cleanup.

## Rebuilding the current modeling schema

The single processor reads both original gzip archives, filters outdoor runs,
joins by workout ID, checks user IDs, and writes schema-version-3 summaries:

```console
python -m scripts.endomondo_process_dataset --summary-only
```

It defaults to the original archives in `../raw/` and a new
`final/planned-workouts.json.gz` with an adjacent build manifest. Override with
`--hr`, `--meta`, and `--output`. Existing outputs and raw storage are protected.
A temporary disk-backed SQLite index is removed after success or failure;
no decompressed sources or intermediate datasets are retained.

The summary contains IDs, UTC start time, distance in miles, start coordinates,
elevation gain/loss in metres, time-weighted average heart rate, temperature,
humidity, and average pace in minutes per mile. The tracked summary includes
temperature and humidity for all 117,902 workouts; fresh raw builds require
enrichment. Invalid measurements remain null. Heart rate is retrospective.
The rebuilt archive uses this schema; the former version-2 join was removed.

Optional migration from a previously joined version-1 or version-2 archive:

```console
python -m scripts.endomondo_process_dataset final/workouts.json.gz --output final/summary.json.gz
```

Paths in this example are relative to the current working directory. Use full
repository-relative paths when running from the repository root. Migration
checks the source manifest/checksum; only migration accepts `--replace`.
The former separate filter, combine, join, and flatten scripts were removed.

## Fill temperature and humidity

Run from the repository root with Python 3.11+:

```console
python -m pip install -r tests/tooling/requirements-cloud-benchmark.txt
python -u scripts/endomondo_process_dataset.py --cloud-step
```

Only direct Google ARCO-ERA5 extraction is supported. Each explicit invocation
downloads one field, saves only workout scalars and source provenance in the
ignored `processed/era5-cache/cloud-scalars.sqlite`, and pauses. Downloaded
global arrays are released from memory. The source summary stays unchanged.
Temperature and dew point require separate steps; both are needed to derive
humidity. This mode accumulates the compact cache rather than publishing a
partially filled dataset. The default command prepares/reuses the summary and
pauses without network access. See the
[local processing guide](../../../README.md#complete-processing-locally).

After all fields have been extracted, `--merge-cloud-weather` fills missing
weather in the summary and updates its manifest without downloading. The
tracked summary has completed this merge. Its manifest records the original
source checksum, matching method, units, field counts, and aggregate digest of
source object checksums. The local cache retains the original source binding.

Deprecated provider clients were removed. Existing legacy download files and
caches are retained locally but are not used by the processor.

The upstream [FitRec dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html)
describes academic-use and redistribution restrictions.
