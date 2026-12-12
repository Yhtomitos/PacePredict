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

# Local read-only model report viewer

Run from the repository root:

```powershell
python scripts/view_model_report.py
```

Open http://127.0.0.1:8050 in your browser. Stop with Ctrl+C.
No additional dependencies are required. The default report is the tracked
`artifacts/gmm-tree-power/result.json`; no model artifacts are loaded.
Use `--report artifacts/gmm-tree-power/report.json` for a local experiment
report or `--port 8051` for another loopback port. The report must contain
`testing_metrics` with `mae_min_per_mile` for each model.

The horizontal chart and accessible values table expose `model` and
`MAE (min/mile)`. Values use four decimal places. Lower is better.
The page contains no external assets or services. It reads the report once
at startup and never modifies it. Restart to load changed results.
Only the report page is served; workspace files are not exposed.

This release is limited to aggregate report viewing: no inference, training,
uploads, or interactive workout forms. Test results are exploratory because
the existing testing partition has been inspected and runners can overlap.

Validation: `python -m unittest tests.test_report_viewer -v`.

## Earlier brainstorm (future ideas, outside current scope)

# Model comparison dashboard brainstorm

Status: planning only. Branch: `plan/model-comparison-dashboard`.
No frontend framework, backend dependency, or implementation is introduced.

## Purpose and audience

Help researchers compare KNN and GMM-plus-tree pace estimates, inspect their
errors, and understand which experimental conditions produced the results.
MAE is an evaluation metric, not another prediction model. Separate aggregate
performance evaluation from predictions for a newly entered workout.

## Proposed first release

### Experiment overview

Choose an experiment/report and show its training and testing counts,
preprocessing, feature schema, model settings, and dataset/model checksums.
Display a persistent note when testing was previously inspected or runners
overlap. Compare models from the same experiment by default; flag incompatible
dataset hashes, filtering rules, units, or testing populations before allowing
cross-experiment comparisons.

A table and horizontal bar chart compare MAE and RMSE in min/mile, alongside
the training-median baseline. Lower is better. Include context-only tree,
GMM-only tree, context-plus-GMM tree, and KNN to reveal the contribution of the
cluster layer. Distinguish standard scaling from selective power transformation.
Do not imply that a small score difference is statistically significant.

### Workout comparison

Use [the example input](../examples/knn_workout.json) as a starting form:

| Input | Example | Unit |
| --- | ---: | --- |
| Distance | 6.2 | miles |
| Elevation gain | 100 | metres |
| Elevation loss | 100 | metres |
| Average heart rate | 150 | BPM |
| Temperature | 18 | Celsius |
| Relative humidity | 60 | percent |

Show predicted pace side by side in minutes:seconds per mile, with numeric
min/mile available for export. Derived finish time can be shown separately.
A missing heart-rate option must remain available: measured average HR is not
known before a run, and population imputation is not a personal fitness estimate.
State whether a result uses measured HR or missing-value imputation.

Prediction cards show model identity and preprocessing. Their disagreement is
not a calibrated confidence interval. A scenario slider can compare responses
to temperature or distance while holding other inputs fixed; call these model
responses, not causal effects. Do not display MAE for one unlabeled new workout.
Only calculate a per-workout absolute error when an observed pace is available.

### Error inspection (later)

Actual-versus-predicted scatter, absolute-error distributions, and subgroup MAE
by distance, weather, elevation, and HR availability. Show sample counts and
use fixed documented bins. Aggregate report JSON alone cannot supply these:
a separate evaluation export needs workout identifier, model identifier,
observed pace, predicted pace, and relevant subgroup context. Keep individual
records local and exclude user IDs/coordinates from public exports.

Use paired error differences on the same workouts for comparisons. Any future
bootstrap interval should account for repeated workouts per runner, requiring
runner grouping internally without exposing identifiers in the dashboard.
Exploration must not feed tuning decisions on the existing test partition.

## Layout sketch

1. Experiment selector and evaluation-scope notice.
2. MAE/RMSE summary table, baseline, and comparison chart.
3. Workout form beside model prediction cards.
4. Expandable methods, provenance, and exclusions.
5. Later: error-analysis tabs and export controls.

## Architecture options

Start with a local dashboard reading aggregate reports. Streamlit is a candidate
for rapid research iteration; React plus a Python API is a candidate if custom
interaction or deployment warrants the extra work. Choose after confirming
whether the audience is local researchers or external users.

The backend should adapt each existing fitted pipeline through a common
prediction interface. Never retrain from a dashboard request. Preserve model
preprocessing and validate input units/ranges. Report-only views should work
without model artifacts; prediction views should explain missing/incompatible
artifacts. Load only allowlisted trusted local joblib files, never uploads or
arbitrary user-provided paths. Do not ship KNN training examples to the browser.

## Development sequence and acceptance criteria

- Inventory current report schemas and fitted-artifact compatibility.
- Define a versioned report/prediction contract and explicit model registry.
- Build read-only aggregate comparisons first, with provenance and limitations.
- Add local prediction only after checking all four artifact loaders.
- Add per-workout evaluation export and error views as a separate feature.
- Verify identical inputs reach each pipeline; UI changes cannot alter training.
- Test units, missing HR, absent artifacts, invalid input, and incompatible runs.
- Verify plotted numbers exactly match reports and provide accessible table views.

## Decisions to refine

Local-only versus hosted; report viewer versus live inference in the first
release; framework choice; audience; and whether subgroup errors justify a new
local evaluation export. No deployment or dependency installation is planned yet.

## Independent tuning runs

Edit `examples/model_search.json` to set independent candidate grids. A tree
pair is `[max_depth, min_samples_leaf]`; `null` means unlimited depth.

```powershell
python -u scripts/compare_models.py --config examples/model_search.json
python scripts/view_model_report.py
```

Each invocation runs candidates sequentially, selects by training-only validation
MAE, refits, and evaluates. The shared output is `artifacts/gmm-tree-power/result.json`.
Previous completed results are retained inside `run_history` in that same file.
Restart the viewer to refresh. The viewer stays read-only; tuning inputs are
provided through the CLI/config file. Do not optimize against testing MAE.
Standalone KNN training provenance remains separate for its checksum evaluator.

## Dashboard parameter search

The dashboard now supports model search submissions. Each model has its own
JSON candidate-grid input and a Run parameter search button. The server permits
one background search at a time, shows running/failure/completion status, and
reloads the report on refresh. The comparison runs candidates sequentially and
selects by internal validation MAE, then evaluates frozen training refits.
Configuration details show requested grids, selected settings and validation
errors, plus preprocessing protocol. Existing results remain visible during a
search. Refresh after completion; no automatic page reload is required.

## Context-tree result and configuration

The comparison runner evaluates KNN, context_tree and gmm_context_tree on
the same testing rows. The chart and MAE table include every model in the
current result.json. Selected model configurations are displayed alongside
validation scores in a dedicated table, including context-tree max_depth
and min_samples_leaf. Context_tree uses processed workout features and
missing indicators directly and does not fit a GMM. Run the comparison
again to refresh results, then refresh the dashboard.

## RMSE selection

Candidates are now selected by lowest internal validation RMSE. MAE and RMSE
remain saved for every candidate and testing evaluation. Existing reports keep
their original selection provenance until a new run completes. The dashboard
chart and MAE table fetch the latest result.json together every two seconds
without browser caching; configuration details update from that same response.

## Displayed error metric

The live chart and values table now display testing RMSE (min/mile), read
from `testing_metrics.*.rmse_min_per_mile` in the latest result.json.
MAE remains available in the report; it is not plotted.

## Selected-candidate display

The first chart and table now display validation RMSE from
`validation.selected`, together with the selected configurations. These differ
from held-out testing scores retained under `testing_metrics`. Dashboard runs
automatically refresh the page once finished and show completion or failure
status. Existing results remain visible while a run is in progress.
