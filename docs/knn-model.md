# Scikit-learn KNN pace baseline

Implementation: [`knn_pace_model.py`](../scripts/knn_pace_model.py).
Gaussian mixture features and tree regression remain deferred.

## Inputs and inference contract

Inputs are distance in miles, elevation gain/loss in metres, measured average
HR in BPM, temperature in Celsius, and humidity in percent. The label is
`pace_min_per_mile`. IDs, timestamps, coordinates, and the label never enter the
similarity calculation. Coordinates already supplied weather lookup.

Measured workout-average HR makes this a retrospective/context-conditioned
estimate when HR is supplied. Before a run, measured HR is unknown: use `null`
for population-median imputation plus a missing flag, not a personal fitness
estimate. Missing-input performance has not been evaluated separately.

## Data quality and preprocessing

Training requires a checksum-verified manifest labelled `partition: training`.
Unsplit pools and testing partitions are rejected. Reserved testing data is
never read by the training command. Datasets remain unchanged.

Labels must be finite and positive. Initial configurable inclusive bounds are
**2-60 min/mile**, excluding extremes observed in source labels (about 0.005 to
96,583 min/mile). These are provisional baseline rules, not validated
physiological thresholds. Change `--min-pace`/`--max-pace` for a separate experiment.
Bounds and exclusions are recorded in the report.

Invalid predictors become missing: booleans/non-finite values, negative
gain/loss, nonpositive HR, or humidity outside `[0,100]`. Distance must be
positive and present; otherwise prediction fails or the training row is excluded.
Entirely missing training columns fail fitting rather than inventing a median.

The scikit-learn Pipeline combines:

1. Training-fitted `SimpleImputer(strategy="median", keep_empty_features=True)`
   followed by `StandardScaler` for six numerical inputs.
2. `MissingIndicator(features="all")`: six unscaled binary flags, supporting
   missingness first encountered at prediction.
3. Euclidean `KNeighborsRegressor(weights="distance")` on the 12 columns.

Inverse-distance weights average neighbors' observed paces. Exact matches follow
sklearn's zero-distance behavior. Equal-distance boundary ties can depend on
fitted row order. Scaling makes units comparable; it is not learned feature
importance. No geographic weighting or calibrated prediction interval is included.

## Internal validation

Seed 42 produces an 80/20 split inside usable training rows. Each candidate
pipeline fits preprocessing only on the internal fitting subset. Minimum
validation MAE selects k; smaller k breaks ties. Refit the selected pipeline on
all usable training rows. Compare against a training-median `DummyRegressor`.

The first local run retained **93,957 of 94,322** training rows, excluding 365
labels. Internal fitting used 75,165 rows and validation 18,792.

| Neighbors | Validation MAE, min/mile | Validation RMSE, min/mile |
| --- | --- | --- |
| 5 | 1.4194 | 2.3988 |
| 15 | 1.3404 | 2.2821 |
| 25 | 1.3236 | 2.2655 |
| 50 (selected) | 1.3178 | 2.2704 |
| Median baseline | 1.5230 | 2.6595 |

These are development scores on the same validation subset used to select k,
not unbiased final test results. Fifty is best among the tested candidates;
it is not established as optimal. Runners can overlap between subsets. This is
not unseen-runner or chronological evaluation. Keep the reserved testing
partition untouched for final comparison with the later Gaussian/tree model.

## Local commands

From the repository root, with Python 3.10+:

```powershell
python -m pip install -r tests/tooling/runtime-requirements.txt
python -u scripts/knn_pace_model.py train --neighbors 5 15 25 50 --min-pace 2 --max-pace 60
python scripts/knn_pace_model.py predict --input examples/knn_workout.json
```

The module form `python -m scripts.knn_pace_model ...` also works. Change
`--training`, `--output`, `--seed`, or `--neighbors` for new experiments.
Use a new output directory: existing artifacts are protected.

`artifacts/knn/model.joblib` saves the fitted pipeline. The adjacent `report.json`
records feature order, source checksum, counts, label bounds, validation scores,
seed, package versions, and model checksum. These files are ignored because KNN
stores fitted training examples. Load trusted locally produced joblib files
only: loading can execute code. Prediction requires the same sklearn version;
reproduce the report's environment rather than moving models between versions.

Runtime dependencies: scikit-learn 1.7.2 and joblib 1.5.3; NumPy, SciPy, and
threadpoolctl are transitive. This sklearn version supports the existing
Python 3.10-3.14 CI matrix. See the [KNN reference](https://scikit-learn.org/1.7/modules/generated/sklearn.neighbors.KNeighborsRegressor.html)
and [model persistence guidance](https://scikit-learn.org/1.7/model_persistence.html).

## Verification

```powershell
python -m unittest tests.test_knn_pace_model -v
python -m unittest discover -s tests -v
python -m ruff check --config tests/tooling/ruff.toml
python -m pyright --project tests/tooling/pyrightconfig.json --pythonpath .venv/Scripts/python.exe
python -m bandit -q -c tests/tooling/bandit.toml -r main.py scripts tests
python -m pip_audit -r tests/tooling/runtime-requirements.txt --strict
```

Pyright's explicit interpreter selects the local virtual environment. Existing
CI installs the runtime manifest and checks the new script/tests automatically;
CI never downloads datasets or trains a full model. Fixtures verify feature
exclusion, numerical inverse-distance behavior, no preprocessing refit during
prediction, newly missing predictors, partition guards, persistence, and CLI use.
