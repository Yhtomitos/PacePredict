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

# Selective power transformation experiment

Run `python -u scripts/compare_models.py` from the repository root.
Output is preserved separately in `artifacts/gmm-tree-power`.

This repeats the existing four-model comparison, seed 42 and candidate grids.
After training-only median imputation, columns with absolute skewness above 1
receive Yeo-Johnson powers (`standardize=False`), followed by standard scaling.
Missing indicators remain unchanged. Selection uses internal fitting rows only;
all preprocessing is refitted on allocated training rows before frozen testing.
All four models receive the same preprocessing. Labels and data filters are
unchanged. The previously inspected testing set provides exploratory comparison,
not an untouched final evaluation. No test outcomes select transformations.

## Results

Test MAE (min/mile), standard scaling versus selective powers:

| Model | Standard | Powers |
|---|---:|---:|
| KNN | 1.3289 | 1.2978 |
| Context tree | 1.4128 | 1.4127 |
| GMM-only tree | 1.5575 | 1.5416 |
| Context + GMM tree | 1.4192 | 1.4196 |

The membership-only model improved modestly, but adding GMM still did not
improve on the context-only tree. KNN remained strongest. Full-training power
columns: distance_miles, elevation_gain_m, elevation_loss_m, relative_humidity_pct.

Full candidate scores and provenance: [results](../artifacts/gmm-tree-power/result.json).

Code is separated into `gmm_tree_data_validation.py` (shared KNN filtering
and selective power preprocessing), `gmm_tree_internal_validation.py`
(training-only selection), and `gmm_tree_model.py` (fitting/prediction).

Comparison orchestration and CLI now live in `scripts/compare_models.py`;
model fitting and frozen prediction remain in `scripts/models/gmm_tree_model.py`.
