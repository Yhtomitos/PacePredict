# PacePredict

Compare running-pace estimators locally: distance-weighted KNN, GMM membership
probabilities followed by one decision-tree regressor, and a training-mean
DummyRegressor baseline. Pace is measured in minutes per mile.

## Start the Dashboard

Use Python 3.10+ (Python 3.12 recommended) and Git LFS. From the repository root:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r tests/tooling/runtime-requirements.txt
git lfs pull
```

On macOS/Linux use `.venv/bin/python` instead of `.venv/Scripts/python.exe`.
The runtime requirements include Matplotlib for evaluation plots. They select
scikit-learn 1.7.2 on Python 3.10 and 1.9.1 on Python 3.11+, plus joblib 1.6.0.
Fitted artifacts require compatible package versions; retrain after changing
scikit-learn rather than loading incompatible artifacts.

Model artifacts and results are local and ignored by Git. On first use, generate
them from the allocated training/testing archives and their build manifests:

```powershell
.venv/Scripts/python.exe -u scripts/compare_models.py
.venv/Scripts/python.exe scripts/view_model_report.py
```

Open http://127.0.0.1:8050. Stop the server with Ctrl+C. If the port is occupied,
use `--port 8051`. To view another complete run, use
`--report artifacts/another-run/result.json`.

## Compare and Tune Models

The first chart and table show **selected-candidate validation RMSE**, not
held-out testing RMSE. Lower is better. MAE and both testing metrics remain in
`artifacts/model-comparison-report/result.json`, with candidate grids, selected
settings, package versions, source checksums and previous runs.

Edit each model's JSON candidate grid, then click **Run Models On Set
Configurations**. KNN uses `neighbours`, a list of candidate neighbor counts.
GMM/tree uses `components` and `tree_grid`: pairs of maximum depth and minimum
samples per leaf; `null` depth means unlimited. The mean dummy baseline has no
input box or tuning parameters. Inputs initially come from the latest saved
search grid, then selected settings, then built-in defaults.

Runs execute in the background, one at a time. Candidates are compared by
internal validation RMSE, then selected configurations are refitted on all
eligible training rows and tested. The page refreshes on completion and shows
status. Report polling runs every five seconds. Restart the server after code
updates. Existing results remain visible while training runs.

The interactive pace graph shows four lines: actual testing pace and each of
the three regressors. Distance in miles is horizontal; pace in min/mile is
vertical. Scroll to zoom, drag to pan, hover for values, toggle legend checkboxes,
and use Reset view. Workouts are post-filtered and sorted by distance; connected
points represent different workouts, not a single run or causal response.
A PNG export and local interactive HTML are saved alongside the report.

For command-line tuning:

```powershell
.venv/Scripts/python.exe -u scripts/compare_models.py --config examples/model_search.json
```

See the [dashboard guide](docs/model-comparison-dashboard.md) for prerequisites,
report fields, troubleshooting and evaluation limits.

## K-Nearest Neighbours Regression

The `knn` model estimates pace from similar training workouts using scikit-learn
`KNeighborsRegressor`. Unlike the GMM/tree pipeline, it operates directly on
processed workout features and does not use cluster membership probabilities.

```text
Six workout features ? training-fitted preprocessing + six missing flags
                    ? nearest training workouts ? weighted pace estimate
```

Distance, elevation gain/loss, average heart rate, temperature and humidity
undergo the same median imputation, selective power transformation and standard
scaling used in the comparison pipeline. Six unscaled missing-value indicators
are appended, giving KNN 12 inputs. Target pace, user/workout IDs, coordinates
and timestamps are excluded from the similarity calculation.

The model uses **Euclidean distance** with **inverse-distance weighting**:
closer workouts contribute more to the predicted average pace. Exact matches
follow scikit-learn's zero-distance handling. KNN fitting stores training examples
and their labels after fitting preprocessing; predictions retrieve neighbours
from those stored examples. No test examples are stored for training.

### KNN Settings and Evaluation

The dashboard's `neighbours` list specifies candidate values for k, such as
`[15, 25, 50]`. Each value is tested separately; smaller k follows local patterns
more closely, while larger k generally smooths predictions. The latest saved
search grid supplies the initial values. The CLI backend also accepts
`neighbors` and records that normalized spelling. Default CLI candidates are
`[5, 15, 25, 50]` when no grid is supplied.

Candidate selection minimizes **internal validation RMSE** on the same split
used by GMM/tree. Preprocessing is fitted on the internal fitting rows only.
The selected k is then refitted on all eligible allocated training rows and
scored on the separate testing partition. Both RMSE and MAE are retained in
result.json. The dashboard's first section shows validation RMSE, while its
four-line distance plot uses testing predictions and actual testing paces.

The mean dummy baseline indicates whether neighbourhood information improves
on a constant training-label prediction. Missing heart rate is imputed from
training data; this does not estimate personal fitness. KNN needs compatible
local fitted artifacts and retains training examples, so its joblib file should
not be exposed publicly. Use the current dashboard workflow above; the
[standalone KNN guide](docs/knn-model.md) describes legacy functionality.

## Gaussian Mixture Model and Decision Tree Regression

The `gmm_context_tree` pipeline uses a **Gaussian Mixture Model (GMM)** to
represent workout context, then feeds its membership probabilities into a
single scikit-learn `DecisionTreeRegressor` to estimate pace.

```text
Six workout features ? training-fitted preprocessing ? GMM probabilities
                    ? one decision-tree regressor ? pace (min/mile)
```

The GMM sees distance, elevation gain/loss, average heart rate, temperature and
humidity after median imputation, selective Yeo-Johnson transformation and
standard scaling. It excludes the six binary missing indicators, IDs,
coordinates, timestamps and target pace. It is unsupervised: pace labels train
the downstream tree, not the GMM.

For K components, `predict_proba` supplies K membership probabilities per
workout. The tree receives **only those probabilities**, not the original
features. This is one regressor for all workouts, not a separate tree per
component. Components represent context groups; they are not independently
validated fitness or effort classes.

### GMM and Decision Tree Settings

- `components`: candidate numbers of Gaussian components, adjustable in the
  dashboard. More components allow finer structure but need not improve pace
  accuracy. The latest report supplies the initial grid; the built-in fallback
  is `[2, 4]`. The CLI search defaults to `[2, 4, 8]` without a config file.
- GMM covariance is fixed to `diag`, allowing different variances per feature
  within each component while omitting within-component cross-covariances.
- GMM uses `n_init=2`, `reg_covar=1e-5`, and the run seed (42 by default).
- `tree_grid` controls candidate tree depth and minimum leaf size. The tree
  uses squared-error splits and predicts its leaf's mean training pace.

Each validation candidate fits preprocessing and the GMM on the internal
fitting subset only. Component count and tree settings are selected jointly
by lowest validation RMSE. The chosen pipeline is then refitted on all eligible
training rows before frozen evaluation on the allocated testing partition.
Both MAE and RMSE remain recorded. Testing results never select settings.

The training-mean dummy baseline provides a constant reference, and KNN provides
a separate contextual regression comparison. Check the current report rather
than assuming that clustering improves accuracy. See the
[preprocessing guide](docs/gmm-tree-power.md) and
[dashboard guide](docs/model-comparison-dashboard.md) for details.

## Evaluation Contract

The six predictors are distance, elevation gain/loss, average heart rate,
temperature and humidity. IDs, timestamps, coordinates and target pace are not
predictors. Fixed quality rules require actual pace in 2?60 min/mile and positive
finite distance. Other invalid inputs become missing values. Training-only
median imputation, selective Yeo-Johnson transformation (absolute skew > 1),
standard scaling and six missing flags are shared. GMM uses the six continuous
columns; its tree receives membership probabilities only. Dummy predictions
are the training-label mean, independent of workout features.

Selection uses an internal 80/20 training split, seed 42. Neither preprocessing
nor models fit testing data. The existing testing partition has already been
inspected, and runners may overlap between partitions: results are exploratory,
not an untouched final evaluation or unseen-runner claim. Measured average HR
is retrospective and cannot be assumed known before a run.

## Training Data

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

## Complete Processing Locally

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

## Validation and Tests

### Direct Cloud ERA5 Benchmark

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
not validation of every workout. Direct cloud ERA5 extraction is now implemented through the cloud-step
workflow described above; these benchmark figures are historical spot checks.

Run fixture tests without downloading or modifying real datasets:

```console
python -B -m unittest discover -s tests -v
```

Static-analysis tools and CI instructions are documented in [tests/README.md](tests/README.md).

## Pace Distribution and Dummy Baseline

```powershell
python -m pip install -r tests/tooling/requirements-plotting.txt
python scripts/plot_pace_distribution.py
```

The script saves `artifacts/pace-distribution.png`: a normal reference bell
curve in percentage density, with training mean and median markers, using only
eligible training labels (2-60 min/mile). It is a normal approximation, not the
empirical distribution. Mean is the constant minimizing training RMSE; median
minimizes training MAE. The supported dummy regressor uses the mean.

## AI Development Usage

The following disclosures identify code generated by Codex during development.
Line numbers refer to the current files on this branch and may shift with future
edits. These files may also contain subsequent human edits; the ranges describe
Codex-generated origins, not exclusive authorship of every current line.
Only files with generation established in this development session are listed;
this is not an exhaustive attribution of the entire repository.

- Line 1 to line 33 of the codes in [scripts/plot_metrics_figure.py](scripts/plot_metrics_figure.py) files were generated by Codex.
- Line 1 to line 107 of the codes in [scripts/plot_pace_distribution.py](scripts/plot_pace_distribution.py) files were generated by Codex.
- Line 1 to line 141 of the codes in [scripts/plot_model_predictions.py](scripts/plot_model_predictions.py) files were generated by Codex.
- Line 1 to line 145 of the codes in [scripts/compare_models.py](scripts/compare_models.py) files were generated by Codex.
- Line 1 to line 550 of the codes in [scripts/view_model_report.py](scripts/view_model_report.py) files were generated by Codex.
- Line 1 to line 336 of the codes in [scripts/models/knn_pace_model.py](scripts/models/knn_pace_model.py) files were generated by Codex.
- Line 1 to line 148 of the codes in [scripts/models/knn_data_validation.py](scripts/models/knn_data_validation.py) files were generated by Codex.
- Line 1 to line 106 of the codes in [scripts/models/knn_internal_validation.py](scripts/models/knn_internal_validation.py) files were generated by Codex.
- Line 1 to line 102 of the codes in [scripts/models/gmm_tree_model.py](scripts/models/gmm_tree_model.py) files were generated by Codex.
- Line 1 to line 55 of the codes in [scripts/models/gmm_tree_data_validation.py](scripts/models/gmm_tree_data_validation.py) files were generated by Codex.
- Line 1 to line 125 of the codes in [scripts/models/gmm_tree_internal_validation.py](scripts/models/gmm_tree_internal_validation.py) files were generated by Codex.
