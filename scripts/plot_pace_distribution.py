"""Plot a percentage-density normal reference for training paces."""

import argparse
import sys
import matplotlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from scripts.models.knn_data_validation import (  # noqa: E402
    DEFAULT_TRAINING,
    load_training,
)


def main():
    """Save a normal reference curve with training mean/median markers."""

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING)

    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/pace-distribution.png"
    )

    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np

    _, pace, counts = load_training(args.training)

    mean, median = float(np.mean(pace)), float(np.median(pace))

    fig, ax = plt.subplots(figsize=(11, 6))

    standard_deviation = float(np.std(pace))
    if standard_deviation <= 0:
        raise ValueError("A bell curve requires nonzero pace variance")
    curve_x = np.linspace(
        mean - 4 * standard_deviation, mean + 4 * standard_deviation, 1000
    )
    density = np.exp(-0.5 * ((curve_x - mean) / standard_deviation) ** 2) / (
        standard_deviation * np.sqrt(2 * np.pi)
    )
    ax.plot(
        curve_x,
        density * 100,
        color="#9333ea",
        linewidth=2,
        label="Normal reference (training mean and standard deviation)",
    )
    ax.fill_between(curve_x, density * 100, color="#9333ea", alpha=0.12)
    ax.axvline(
        mean,
        color="#dc2626",
        linestyle="--",
        label=f"Mean: {mean:.3f} min/mile",
    )

    ax.axvline(
        median,
        color="#15803d",
        linestyle="--",
        label=f"Median: {median:.3f} min/mile",
    )

    ax.set(
        xlabel="Average pace (min/mile)",
        ylabel="Percentage of total workouts (%)",
        title="Training pace distribution (eligible labels: 2–60 min/mile)",
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(args.output, dpi=160)

    plt.close(fig)

    print(
        f"Training records: {len(pace):,}; excluded labels: "
        f"{counts['excluded_target']:,}"
    )

    print(f"Mean: {mean:.6f}; median: {median:.6f} min/mile")

    print(f"Saved: {args.output}")

    print("Mean minimizes RMSE; median minimizes MAE.")


if __name__ == "__main__":
    main()
