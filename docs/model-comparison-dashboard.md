# Local model comparison dashboard

Follow the [README quick start](../README.md#start-the-dashboard). Python 3.10+
is supported; Python 3.12 is recommended. Install the complete
[runtime requirements](../tests/tooling/runtime-requirements.txt). No Node,
frontend build, API token, browser plugin or hosted service is required.

## Files required

- Training: `training-data/model-training/processed/final/training-workouts.json.gz`.
- Testing: `training-data/model-training/testing/testing-workouts.json.gz`.
- Each archive's checksum-bearing `.build.json` manifest.
- Initial results: run `python -u scripts/compare_models.py`.

Git LFS downloads the tracked archives. A checkout containing pointer files
cannot train models. Raw archives and weather extraction are unnecessary if the
allocated enriched archives are already available.

## Start and use

```powershell
python scripts/view_model_report.py
```

Open http://127.0.0.1:8050. `--port` changes the loopback port; `--report` chooses
an existing result.json. The default is
`artifacts/model-comparison-report/result.json`. This directory also contains
trusted local model bundles, `pace-comparison.png` and `pace-comparison.html`.
The deprecated standalone KNN artifacts are not used by the dashboard.

The results chart/table show validation RMSE from `validation.selected`, with
legacy reports falling back to `testing_metrics`. Keep validation and testing
scores distinct when comparing numbers. Configuration Details identifies the
search grid, selected settings, and preprocessing protocol. MAE is retained in
the JSON, not plotted in the RMSE chart.

### Parameter inputs

- KNN `neighbours`: candidate counts of similar workouts; the backend also
  accepts `neighbors` and records the normalized spelling.
- GMM/tree `components`: candidate Gaussian component counts.
- GMM/tree `tree_grid`: `[max_depth, min_samples_leaf]` pairs. `null` permits
  unlimited depth. Larger leaf sizes generally give smoother predictions.
- Mean dummy: no parameters or text box; always included automatically.

The current controls accept 1?10 neighbor/component candidates (integers
1?100), and 1?10 tree pairs (depth 1?50 or null; leaf size 1?10,000).
The backend skips neighbor counts exceeding the internal fitting size and
rejects a grid with no usable neighbor candidates.

Inputs load from the saved search configuration, with selected-setting and
built-in fallbacks. Clicking Run Models On Set Configurations starts one
sequential search in the background. Settings are chosen by validation RMSE,
not test performance. Completed runs replace result.json atomically and retain
previous completed results inside `run_history`. Failures show status; inspect
the terminal for details. Polling is every five seconds, with a completion
refresh. Restart after code edits; refreshing a browser does not restart Python.

### Interactive pace graph

Actual pace and all three model predictions use the same eligible testing rows.
The x-axis is raw distance in miles, y-axis pace in min/mile. Hover, zoom, pan,
line toggles and Reset view operate locally, without external scripts.
Distance sorting preserves alignment across all lines. No aggregation or
smoothing is applied, so dense curves can be noisy. Missing predictor values
are imputed by frozen training preprocessing, not dropped at plotting time.
The PNG is an export; the dashboard embeds the interactive HTML.

## Report and model ownership

`compare_models.py` performs validation, final fitting, testing, plotting and
report publication. The viewer starts that runner, reads saved results, and
serves only its fixed routes on 127.0.0.1. Never load untrusted joblib bundles.
KNN artifacts contain training examples; do not expose them to the browser.
Individual testing distances, actual paces and predictions are included in the
local interactive graph; do not treat it as an anonymized aggregate export.

## Troubleshooting

- Missing result.json: run the comparison once before starting the viewer.
- Missing plots: rerun with current plotting dependencies installed.
- Stale view: confirm the server's `--report` path, restart Python after edits,
  and allow five seconds after report publication.
- Values differ from testing metrics: the first section plots validation RMSE.
- Search fails: check JSON syntax, bounds, archive manifests, terminal status,
  and installed packages. Only one dashboard search runs at a time.
- Changed environment: regenerate fitted artifacts rather than reuse bundles
  produced with a different scikit-learn version.

## Interpretation

Filtering is fixed at pace 2?60 min/mile and positive finite distance. All learned
preprocessing is training-only. GMM membership probabilities are contextual
features, not validated fitness/effort labels. Testing has previously been
inspected; runner overlap is allowed. Further tuning should use training-only
validation. No significance or calibrated uncertainty claim is provided.

## Development checks

```powershell
python -m pip install -r tests/tooling/requirements.txt
python -m unittest discover -s tests -q
python -m ruff check --config tests/tooling/ruff.toml
python -m ruff format --check --config tests/tooling/ruff.toml
python -m pyright --project tests/tooling/pyrightconfig.json
```

Developer requirements include runtime requirements, which include plotting.
Cloud extraction dependencies remain optional and separate.
