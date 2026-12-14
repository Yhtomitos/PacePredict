> Legacy standalone KNN guide. Dashboard users should follow the
> [dashboard guide](model-comparison-dashboard.md). The dashboard uses its own
> comparison bundles and consolidated result.json, with power preprocessing and
> RMSE-based selection. Commands and scores below describe the earlier standalone
> baseline; its default artifacts have been removed. Runtime dependencies are
> maintained in [runtime-requirements.txt](../tests/tooling/runtime-requirements.txt).

# Scikit-learn KNN pace baseline

Implementation: [`knn_pace_model.py`](../scripts/models/knn_pace_model.py).
The workflow is separated into three scripts under `scripts/models/`:

- [Feature validation and filtering](../scripts/models/knn_data_validation.py)
  verifies partitions, filters labels, and constructs numeric feature arrays.
  It does not fit preprocessing or modify source datasets.
- [Internal validation](../scripts/models/knn_internal_validation.py) optionally
  compares neighbor counts on an 80/20 training-only holdout. Each candidate
  fits its imputation/scaling on the fitting subset only. It outputs a JSON
  report and never reads the allocated testing partition or saves a final model.
- [Model](../scripts/models/knn_pace_model.py) builds the sklearn pipeline,
  fits all eligible training rows using an explicitly chosen k, persists it,
  predicts, and evaluates the frozen model on allocated testing data.

Internal validation is optional and is not invoked by `train`. To reproduce
selection, inspect its report and pass the selected k explicitly to `train`.
The existing fitted artifacts and recorded scores are unchanged by this refactor.

The separate [GMM/tree comparison](gmm-tree-comparison.md) now evaluates
three tree schemes against the same KNN baseline.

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

## Allocated training and testing protocol

The current training command uses **all 93,957 eligible allocated training
workouts** in one fit, with fixed `k=50`. It does not reserve an internal
validation subset or tune parameters. Of the 94,322 allocated training rows,
365 fail the documented target-quality policy. Preprocessing is fitted only
on these eligible training rows.

The separate `evaluate` command loads the frozen model, verifies training
provenance and disjoint workout IDs, and predicts the allocated testing data.
It applies the same previously fixed label bounds: 23,497 of 23,580 testing
rows are scorable, and 83 are excluded for missing/invalid/out-of-range labels.
Neither preprocessing nor KNN is fitted during testing. The comparison baseline
uses the stored training-label median, not a median calculated from testing.

| Model | Allocated testing MAE, min/mile | Allocated testing RMSE, min/mile |
| --- | --- | --- |
| KNN, fixed 50 neighbors | 1.3289 | 2.3703 |
| Training-median baseline | 1.5567 | 2.7780 |

The original development run did use an internal 80/20 training split to compare
5, 15, 25, and 50 neighbors before refitting on all eligible training rows.
Its 1.3178 MAE was an internal validation score, not a held-out test score.
Fifty was selected in that earlier training-only experiment, not using testing.
The historical model/report is retained in `artifacts/knn-internal-validation/`.
The current fixed-configuration fit happens to produce identical fitted model
bytes, since the original model was already refitted on all eligible rows.

This is a workout-level holdout; runners can overlap. It does not establish
unseen-runner or chronological performance. Do not tune parameters or cleaning
rules based on the testing results, and do not present future comparisons on
this now-inspected testing partition as a completely untouched final evaluation.

## Local commands

From the repository root, with Python 3.10+:

```powershell
python -m pip install -r tests/tooling/runtime-requirements.txt
python scripts/models/knn_data_validation.py
# Optional training-only selection; do not tune against the inspected testing set.
python scripts/models/knn_internal_validation.py --neighbors 5 15 25 50
python -u scripts/models/knn_pace_model.py train --neighbors 50 --min-pace 2 --max-pace 60
python scripts/models/knn_pace_model.py evaluate
python scripts/models/knn_pace_model.py predict --input examples/knn_workout.json
```

The module form `python -m scripts.models.knn_pace_model ...` also works. Change
`--training`, `--output`, or the fixed `--neighbors` for training experiments.
Use a new output directory: existing artifacts are protected.

`artifacts/knn/model.joblib` saves the fitted pipeline. The adjacent `report.json`
records feature order, source checksum, counts, label bounds, training protocol,
package versions, and model checksum. `evaluate` appends allocated testing
counts, exclusions, metrics, and checks that model bytes stay unchanged. These files are ignored because KNN
stores fitted training examples. Load trusted locally produced joblib files
only: loading can execute code. Prediction requires the same sklearn version;
reproduce the report's environment rather than moving models between versions.

Runtime dependencies: scikit-learn 1.7.2 on Python 3.10 and 1.9.1 on Python
3.11+, plus joblib 1.6.0; NumPy, SciPy, and threadpoolctl are transitive. Use
the version installed by `runtime-requirements.txt` and recorded in the report
when reproducing a model environment. See the [KNN reference](https://scikit-learn.org/1.7/modules/generated/sklearn.neighbors.KNeighborsRegressor.html)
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

## Deprecated standalone artifacts

The local `artifacts/knn` directory has been removed. Dashboard comparisons
use `artifacts/model-comparison-report/knn.joblib` and the shared `result.json`.
The standalone CLI remains legacy functionality: its default artifacts are no
longer supplied. Running its training command explicitly can recreate them.
Comparison bundles use a different schema; do not pass them to the legacy
standalone loader.
