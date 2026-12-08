> Current supported comparison: KNN versus `gmm_context_tree` only.
> The latter fits a GMM on preprocessed continuous workout features and feeds
> only its membership probabilities to one decision-tree regressor. Original
> context-only and context-plus-membership trees are retired. Earlier multi-model
> comparisons below are historical, not the current dashboard contract.

> Historical non-power results retained for reference. Its implementation and
> tests were retired; current commands run the power-transformed comparison.

# GMM and decision-tree comparison

Implementation: [comparison script](../scripts/compare_models.py).
Complete aggregate settings, scores, hashes, and environment versions:
[results JSON](../artifacts/gmm-tree-power/result.json).

## Fair comparison protocol

All models use the same six contextual fields and the existing KNN data-quality
rules: fixed inclusive pace bounds 2?60 min/mile, positive distance, and missing
predictor handling. IDs, coordinates, timestamps, and target pace are excluded
from predictors. Source datasets and the existing KNN artifacts are unchanged.

Use 93,957 eligible training rows from the allocated 94,322. Make one identical
80/20 training-only split (seed 42): 75,165 fitting and 18,792 validation rows.
Fit median imputation, standardization, and six unscaled missing indicators
on the fitting rows only, once, and share the resulting 12-column matrix among
all candidates. Never fit preprocessing on validation or testing rows.

GMM fits only the six imputed/scaled continuous columns. Binary missing flags
are excluded from the Gaussian density assumption. Context regressors retain
all 12 columns, exactly as KNN does. Membership-only regression intentionally
has a reduced representation: one probability per component. The combined
scheme appends probabilities to all 12 contextual columns. Every scheme uses
one regressor, not a separate regressor per cluster.

Candidate search, selected by lowest validation MAE:

- KNN: 5, 15, 25, 50 neighbors; inverse-distance Euclidean weighting.
- Each tree: `(max_depth, min_samples_leaf)` of `(6,50)`, `(10,50)`,
  `(None,50)`, `(None,200)`; squared-error splitting and seed 42.
- GMM: 2, 4, 8 components; diagonal covariance, `n_init=2`,
  `reg_covar=1e-5`, seed 42, remaining sklearn defaults.

This gives four KNN candidates, four context-tree candidates, and 12 candidates
for each GMM scheme. Preprocessing and sample allocation are equal, but tuning
budgets are not identical because GMM introduces an extra hyperparameter.
This is a controlled baseline comparison, not an exhaustive search.

Freeze all selected settings before loading testing feature/label arrays.
Refit common preprocessing, GMMs, and regressors on all eligible training rows.
Then evaluate the same 23,497 eligible testing rows from 23,580 allocated rows;
83 labels fail the previously fixed rules. Check disjoint workout IDs and model
artifact checksums. Stored models are local trusted joblib bundles; never load
untrusted joblib files. The training-median baseline uses training labels only.

## Results

Errors are minutes per mile; lower is better.

| Scheme | Selected settings | Validation MAE | Test MAE | Test RMSE |
| --- | --- | ---: | ---: | ---: |
| KNN | k=50 | 1.3178 | 1.3289 | 2.3703 |
| Context ? tree | depth 10, leaf 50 | 1.3921 | 1.4128 | 2.4243 |
| GMM probabilities ? tree | 8 components, depth 10, leaf 50 | 1.5157 | 1.5575 | 2.6556 |
| Context + GMM ? tree | 4 components, depth 10, leaf 50 | 1.3920 | 1.4192 | 2.4235 |
| Training-median baseline | constant training median | ? | 1.5567 | 2.7780 |

Both selected final GMMs converged. KNN reproduces the existing KNN test metrics.
Adding memberships did not improve tree test MAE in this experiment. GMM-only
features discarded useful predictive information under these settings.
The combined model's tiny validation advantage did not carry over to test MAE.
Do not choose new settings based on these testing outcomes.

## Limits and next experiments

The test partition was already inspected during KNN development. These are
reused-holdout comparisons, not a fresh untouched final evaluation. Runners
can occur in both partitions: this measures unseen workouts, not unseen runners
or future chronological performance. Average measured HR retains the existing
retrospective inference contract. Missing-HR performance is not separately tested.

One seed/split supplies no confidence interval or significance claim. Assess
robustness with repeated training-only validation or grouped cross-validation
before making stronger model-selection claims. GMM components are context
groups, not validated effort or fitness labels. Diagonal GMM covariance and
single decision trees are limited baselines; other covariance structures and
ensembles remain future training-only experiments.

## Reproduction

From the repository root in the existing environment:

```powershell
python -m pip install -r tests/tooling/runtime-requirements.txt
python -u scripts/compare_models.py --output artifacts/gmm-tree-comparison-new
python -m unittest tests.test_power_preprocessing -v
```

Module invocation `python -m scripts.compare_models` is also supported.
Use `--training`, `--testing`, and `--seed` to make explicit separate experiments.
Existing output directories are protected. The script prints stage progress and
writes four model bundles and an aggregate report; it does not alter datasets.
The tracked results JSON contains no individual workout records. Local fitted
artifacts stay ignored because KNN stores training examples.
