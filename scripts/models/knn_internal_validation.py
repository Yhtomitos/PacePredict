"""Compare KNN configurations using only an internal training holdout.

Input: Allocated training archive, candidate neighbor counts, and split seed.
Output: Validation metrics; no fitted artifact or testing-data access.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.models.knn_data_validation import (  # noqa: E402 - direct-script path bootstrap
    DEFAULT_TRAINING,
    load_training,
)
from scripts.models.knn_pace_model import (  # noqa: E402 - direct-script path bootstrap
    make_pipeline,
    regression_metrics,
)


def validate_knn(
    training: Path,
    *,
    candidates: tuple[int, ...] = (5, 15, 25, 50),
    seed: int = 42,
    min_pace: float = 2,
    max_pace: float = 60,
) -> dict[str, Any]:
    """Select k on an 80/20 split confined to allocated training rows.

    Input: Training archive, candidate k values, seed and label bounds.
    Output: Scores and selected k; preprocessing fits the fitting subset only.
    """
    x, y, data = load_training(training, min_pace=min_pace, max_pace=max_pace)
    x_fit, x_val, y_fit, y_val = train_test_split(
        x, y, test_size=0.2, random_state=seed
    )
    if not candidates or any(
        type(k) is not int or not 1 <= k <= len(y_fit) for k in candidates
    ):
        raise ValueError(
            "Candidates must fit within the internal fitting size"
        )
    scores = []
    for k in candidates:
        model = make_pipeline(k).fit(x_fit, y_fit)
        scores.append(
            {"neighbors": k, **regression_metrics(y_val, model.predict(x_val))}
        )
    best = min(
        scores,
        key=lambda result: (result["rmse_min_per_mile"], result["neighbors"]),
    )
    return {
        "scheme": "80/20 training-only holdout",
        "selection_metric": "rmse_min_per_mile",
        "seed": seed,
        "data": data,
        "fitting_records": len(y_fit),
        "validation_records": len(y_val),
        "selected_neighbors": best["neighbors"],
        "candidates": scores,
        "reserved_testing_evaluated": False,
    }


def main() -> None:
    """Run optional training-only model selection.

    Input: CLI training path, candidates, seed and quality bounds.
    Output: JSON validation report on stdout; datasets remain unchanged.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument(
        "--neighbors", nargs="+", type=int, default=[5, 15, 25, 50]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-pace", type=float, default=2)
    parser.add_argument("--max-pace", type=float, default=60)
    args = parser.parse_args()
    print(
        json.dumps(
            validate_knn(
                args.training,
                candidates=tuple(args.neighbors),
                seed=args.seed,
                min_pace=args.min_pace,
                max_pace=args.max_pace,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
