import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

report = json.loads(
    Path("artifacts/model-comparison-report/result.json").read_text())
models = ["knn", "gmm_context_tree", "dummy_mean"]
labels = ["KNN", "GMM + tree", "Training mean"]
validation = [report["validation"]["selected"][m]["rmse_min_per_mile"] 
                for m in models]
testing = [report["testing_metrics"][m]["rmse_min_per_mile"] 
                for m in models]
x = np.arange(len(models))
fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
for offset, values, name, color in [(-0.19, validation, "Validation", "#527fa3"), 
                                    (0.19, testing, "Test", "#d48142")]:
    bars = ax.bar(x + offset, values, 0.36, label=name, color=color)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
ax.set_xticks(x, labels)
ax.set_ylabel("RMSE (min/mile)")
ax.set_ylim(0, 3.25)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncols=2)
fig.savefig("artifacts/model-errors.png", dpi=200)
