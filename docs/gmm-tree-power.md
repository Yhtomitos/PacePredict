# Power-transformed model comparison

For running the dashboard and tuning, use the
[dashboard guide](model-comparison-dashboard.md).

Current models are KNN, `gmm_context_tree` and `dummy_mean`.
`gmm_tree_data_validation.py` reuses shared KNN filtering and inserts
Yeo-Johnson transformation for columns with absolute fitting-data skewness
above 1. This threshold concerns skewness, not standard deviation.
Median imputation precedes transformation and StandardScaler follows it.
Six missing flags are kept untransformed. This is not Min-Max normalization.

GMM fits only the six processed continuous columns. Its single decision tree
receives only membership probabilities, excluding raw context and missing flags.
The mean dummy regressor predicts the fitting-label mean for validation and
is refitted on all eligible training labels for final testing. It has no grid.

The runner uses identical seed-42 internal 80/20 splits and training-fitted
preprocessing. It selects by validation RMSE, preserves MAE, refits selected
models, and evaluates disjoint allocated testing workouts. Candidate grids
are configurable independently. GMM introduces more tuning dimensions than
KNN; searches do not necessarily have equal candidate budgets.

Results live only in local `artifacts/model-comparison-report/result.json`.
Do not cite a fixed historical score as the current result after new searches.
The dashboard's first section displays selected validation scores; testing
metrics remain under `testing_metrics`. The interactive four-line graph uses
testing predictions and actual labels after filtering.

Install [runtime requirements](../tests/tooling/runtime-requirements.txt),
including Matplotlib, before evaluating. Historical context-only and combined
context/GMM trees are retired. See [comparison history](gmm-tree-comparison.md).
