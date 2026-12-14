# Model comparison history and current entry point

The original experiment compared a context-only decision tree, a GMM-only tree,
a context-plus-GMM tree and KNN, initially with standard scaling and then
selective power transformation. The context-only and combined trees have since
been removed. The GMM-only tree is now named `gmm_context_tree`.

The supported comparison is KNN, GMM membership probabilities followed by
one decision-tree regressor, and a fixed training-mean dummy baseline.
Current configuration selection uses validation RMSE, not the earlier MAE
selection rule. Both error metrics remain reported.

Use [the dashboard guide](model-comparison-dashboard.md) for current commands,
parameters and result interpretation, or [preprocessing details](gmm-tree-power.md).
The authoritative current scores are in local
`artifacts/model-comparison-report/result.json`; historical duplicated result
files are no longer maintained. Previous runs can appear in `run_history`.

Results are exploratory because the testing partition has already been
inspected and runners may overlap. No improvement or significance claim should
be inferred from historical tables without checking that runs share datasets,
preprocessing, settings, and evaluation scope.
