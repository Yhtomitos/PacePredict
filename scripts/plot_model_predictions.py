"""Plot aligned testing predictions and actual pace against distance."""

from pathlib import Path

import numpy as np


def plot_predictions(distance, actual, predictions, output: Path):
    """Save four lines sorted by distance, preserving workout alignment.

    Input: Raw testing miles, observed pace, three prediction arrays, PNG path.
    Output: Atomic PNG publication; no fitting or sampling of testing records.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    distance = np.asarray(distance)
    actual = np.asarray(actual)
    if set(predictions) != {"knn", "gmm_context_tree", "dummy_mean"}:
        raise ValueError("Expected KNN, GMM context tree and mean dummy")
    series = {"Actual pace": actual, **predictions}
    if not len(distance) or any(
        np.asarray(values).shape != distance.shape
        for values in series.values()
    ):
        raise ValueError("Plot arrays must be nonempty and aligned")
    order = np.argsort(distance, kind="stable")
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, values in series.items():
        ax.plot(
            distance[order],
            np.asarray(values)[order],
            label=name,
            linewidth=1,
            alpha=0.8,
        )
    ax.set(
        xlabel="Distance (miles)",
        ylabel="Pace (min/mile)",
        title="Testing workouts: actual and predicted average pace",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    try:
        fig.savefig(temporary, format="png", dpi=150)
        temporary.replace(output)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)
