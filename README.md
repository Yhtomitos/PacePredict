> Current baseline: `dummy_mean` replaces context_tree. It uses sklearn
> DummyRegressor(strategy="mean"), fitted only on training labels. Internal
> validation uses the internal fitting mean; final testing uses the complete
> eligible training mean. MAE and RMSE are both retained. No tuning is needed.

> Context-only baseline restored: the supported comparison now includes KNN,
> `context_tree` (original processed features plus missing flags), and
> `gmm_context_tree` (GMM probabilities only). Context-only tree routing is
> restored from commit `6742a66`. All three share the same preprocessing and
> internal fitting/validation split; context_tree does not fit a GMM.
> Old two-model descriptions below are superseded by this contract.

> Current supported comparison: KNN versus `gmm_context_tree` only.
> The latter fits a GMM on preprocessed continuous workout features and feeds
> only its membership probabilities to one decision-tree regressor. Original
> context-only and context-plus-membership trees are retired. Earlier multi-model
> comparisons below are historical, not the current dashboard contract.

# PacePredict

PacePredict estimates average running pace using KNN and Gaussian-mixture
features followed by decision-tree regression.

## KNN pace model

The first baseline uses scikit-learn distance-weighted KNN with training-fitted
preprocessing. It predicts average pace from distance, elevation gain/loss,
measured average HR, temperature, and humidity. See the
[model guide](docs/knn-model.md) for missing values, training commands,
provisional label filtering, and validation results.

```powershell
python -m pip install -r tests/tooling/runtime-requirements.txt
python -u scripts/models/knn_pace_model.py train --neighbors 50
python scripts/models/knn_pace_model.py evaluate
python scripts/models/knn_pace_model.py predict --input examples/knn_workout.json
```

Training fits all eligible allocated training rows and writes ignored local
artifacts. The explicit `evaluate` command scores the frozen model on the
allocated testing partition. Current test MAE is 1.3289 min/mile across 23,497
scorable testing rows; 83 labels fail the fixed quality policy. This standalone
KNN command uses standard scaling; the power-transform comparison below is
a separate experiment.

## GMM/tree model and comparison

The power-transformed implementation is split into:

- [Data validation](scripts/models/gmm_tree_data_validation.py): reuses KNN
  filtering and adds training-fitted selective Yeo-Johnson preprocessing.
- [Internal validation](scripts/models/gmm_tree_internal_validation.py): selects
  settings on an 80/20 split confined to allocated training data, seed 42.
- [Model fitting and prediction](scripts/models/gmm_tree_model.py): fits one
  decision-tree regressor using context, GMM membership probabilities, or both.
- [Comparison runner](scripts/compare_models.py): selects, refits, saves, and
  evaluates all three tree schemes and a KNN control.

```powershell
python -u scripts/compare_models.py --output artifacts/comparison-new
```

Use a new output directory; existing artifacts are protected. Optional arguments
are `--training`, `--testing`, and `--seed`. Fitted models and reports stay local
under the ignored artifacts directory. Load only trusted joblib artifacts.

Every scheme shares filtering, median imputation, scaling, and missing flags.
Columns with absolute fitting-data skewness above 1 receive Yeo-Johnson powers
before scaling; missing flags remain untransformed. The GMM uses only the six
continuous columns. Settings and preprocessing are learned on internal fitting
rows, then selected models are refitted on all 93,957 eligible training rows.
Testing uses the same 23,497 eligible allocated testing rows for every model.
Testing data is never used to fit preprocessing, GMMs, or regressors.

| Model | Standard-scaling test MAE | Power-transform test MAE |
| --- | ---: | ---: |
| KNN | 1.3289 | 1.2978 |
| Context ? tree | 1.4128 | 1.4127 |
| GMM probabilities ? tree | 1.5575 | 1.5416 |
| Context + GMM ? tree | 1.4192 | 1.4196 |

Errors are minutes per mile. GMM-only features improved modestly with powers,
but adding memberships did not improve the context-only tree's test MAE.
See the [power experiment](docs/gmm-tree-power.md) and
[complete results](artifacts/gmm-tree-power/result.json) for settings and provenance.
The non-power GMM implementation was retired; its recorded results are retained
as historical reference.

These are exploratory comparisons on a previously inspected workout holdout.
Runners can overlap between partitions, and no statistical significance is
claimed. Measured workout-average heart rate makes supplied-HR estimates
retrospective; it cannot be assumed known before a run.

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
checks user IDs, and summarizes sensor arrays. The tracked summary now includes
ERA5 temperature and humidity for all 117,902 workouts. Fresh raw builds leave
weather null until local enrichment. Invalid measurements remain null.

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

From the repository root, run the summary stage with Python 3.10+:

```powershell
python -u scripts/endomondo_process_dataset.py
```

This filters outdoor runs from both raw gzip archives, joins by workout ID,
creates the summary, and **pauses without making network requests**. A verified
existing summary is reused. Raw inputs and existing datasets are preserved.

Weather retrieval uses only direct Google ARCO-ERA5 cloud extraction. With
Python 3.11+, install the optional decoder and explicitly run one download:

```powershell
python -m pip install -r tests/tooling/requirements-cloud-benchmark.txt
python -u scripts/endomondo_process_dataset.py --cloud-step
```

Each step downloads one temperature or dew-point field, extracts needed scalar
values, releases the global array, and pauses. Rerun only when ready to continue.
The compact resumable cache is `processed/era5-cache/cloud-scalars.sqlite` under
`training-data/model-training/`. Use `--era5-cache PATH` to relocate it and
`--weather-input PATH` with `--cloud-step` to select another verified summary.
The cache is bound to the source checksum and store. Transient failures use
exponential backoff and respect `Retry-After`; failed steps do not advance progress.
No token or CDS account is required by this cloud mode. The retired Open-Meteo
and ECMWF CDS download clients and their command-line options were removed.
Existing local legacy caches are preserved, but are no longer read by the script.

The current summary contains 117,902 workouts requiring 28,255 unique UTC hours
and 56,510 field objects. Retrieval currently accumulates scalar values only;
publication is a separate local step, not performed by `--cloud-step`:

```powershell
python -u scripts/endomondo_process_dataset.py --merge-cloud-weather
```

This fills missing temperature/humidity in the existing summary and updates
its build manifest. It verifies the original source checksum against the cache,
rejects incomplete downloads or missing workout scalars, converts Kelvin to
Celsius, and derives humidity using the Magnus equation. Workouts are matched
by their rounded UTC start hour and nearest grid coordinates. IDs, row order,
non-weather fields, and existing non-null weather values are preserved.
To retain the original summary, specify `--weather-input SOURCE --output NEW`.
The cache remains bound to the pre-merge source checksum for provenance;
do not rerun extraction or merge against the already enriched source.
The tracked dataset has completed this merge, with no missing weather values.
Existing non-weather data remains unchanged. Measured average
heart rate is retrospective and cannot be assumed known before a planned run.

For an already enriched archive, split without downloading:

```powershell
python -u scripts/endomondo_process_dataset.py --split-input PATH --test-size 23580
```

Default outputs are `processed/final/training-workouts.json.gz` and
`testing/testing-workouts.json.gz` under `training-data/model-training/`.
Missing weather prevents splitting unless explicitly allowed with
`--allow-missing-weather`. Keep the unsplit pool out of model training to avoid
including testing workouts. Run `--help` for path overrides.

The current split contains **94,322 training** and **23,580 testing** workouts.
Joint strata use distance, elevation gain, elevation loss, humidity,
temperature, and measured average heart rate. The split uses seed 42 and
proportional largest-remainder allocation across 3,604 occupied strata;
seeded SHA-256 ID ranks select workouts without replacement. See the
[sampling scheme](training-data/model-training/testing/README.md) for fixed
boundaries, missing-value handling, and evaluation limitations. Both partition
manifests retain per-stratum quotas, source checksum, and feature order.

## Validation and tests

### Direct cloud ERA5 benchmark

For download-by-download processing with minimal retained storage, run:

```powershell
python -u scripts/endomondo_process_dataset.py --cloud-step
```

To pause at a cumulative checkpoint instead, use
`--cloud-step --cloud-until 1000`, then `--cloud-until 2000` after confirming
continuation. Each invocation processes at most 1,000 new fields, commits after
every field, and exits at the checkpoint. Omitting `--cloud-until` retains the
single-field behavior. Progress prints every 25 fields.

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
uninterrupted retrieval time. Downloads remain paused between explicit steps.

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

See the [GMM/decision-tree comparison](docs/gmm-tree-comparison.md) for the
three tree schemes, shared KNN preprocessing, results, and reproduction.

## Local report viewer

Run `python scripts/view_model_report.py` and open http://127.0.0.1:8050
to view the model MAE chart and values table. This reads existing aggregate
reports only. See the [viewer guide](docs/model-comparison-dashboard.md).

## Pace distribution and dummy baseline

```powershell
python -m pip install -r tests/tooling/requirements-plotting.txt
python scripts/plot_pace_distribution.py
```

The script saves `artifacts/pace-distribution.png`, plotting eligible training
pace labels (2?60 min/mile) with mean and median markers. No testing data is
read. Mean is the constant minimizing training RMSE; median minimizes training
MAE. Skewness alone is not the strategy-selection criterion. The context tree
is retained until the replacement dummy strategy is chosen.
