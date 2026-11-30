# Stratified testing dataset

`testing-workouts.json.gz` contains **23,580 workouts**, held out from the
117,902-workout enriched source pool. The complementary
[`training-workouts.json.gz`](../processed/final/training-workouts.json.gz)
contains **94,322 workouts**. IDs do not overlap; their union is the entire
source pool, and all record fields and relative source order are preserved.
Train and tune using the training partition only. The unsplit
[`planned-workouts.json.gz`](../processed/final/planned-workouts.json.gz)
still contains both partitions and must not be treated as the training set.

## Stratum definition

Each workout receives a joint six-element key in this order:

| Input | Units | Fixed bin boundaries |
| --- | --- | --- |
| Distance | miles | 3, 6, 13, 26 |
| Elevation gain | metres | 50, 200, 500, 1,000 |
| Elevation loss | metres | 50, 200, 500, 1,000 |
| Relative humidity | percent | 40, 60, 80 |
| Temperature | Celsius | 0, 10, 20, 30 |
| Measured average heart rate | BPM | 120, 140, 160, 180 |

Bins are lower-inclusive: a boundary value enters the higher bin. For example,
distance bins are `(0, 3)`, `[3, 6)`, `[6, 13)`, `[13, 26)`, and `[26, infinity)`.
Elevation gain and loss are binned independently, so uphill and downhill runs
with equal total elevation change can belong to different strata. Fixed
boundaries are coarse context categories chosen before sampling; they are not
learned from average pace. HR categories are not personalized effort zones.

Missing/invalid values use bin `-1`, independently for each feature, with no
imputation or row deletion. Distance and HR must be positive finite numbers;
gain/loss nonnegative finite numbers; temperature finite; humidity in `[0,100]`.
No additional physiological HR cutoff is applied. Across the source pool,
23,722 workouts have missing/invalid HR, 63 distance, 262 gain, and 264 loss.
These counts can overlap. All source workouts have valid temperature/humidity.

## Allocation and selection

For each occupied stratum with `n_s` workouts, calculate the ideal test quota
`n_s * 23580 / 117902`. First take each quota's floor. Allocate the remaining
places to the largest fractional remainders; seeded hash ranks break ties.
This produces exactly 23,580 test records with every stratum's quota differing
from its ideal by less than one record.

Within each stratum, select the required number of workouts with the lowest
SHA-256 ranks of the processor's encoded `[42, workout_id]`. This provides
deterministic seeded sampling without replacement, independent of source row
order. Both outputs preserve the relative source order of selected records.

There are **3,604 occupied strata**: all occur in training, and **2,308** occur
in testing. Sparse strata may receive zero test places; no minimum quota or
oversampling is imposed. The adjacent testing build manifest and the training
build manifest record boundaries, feature order, seed, per-stratum counts,
source checksum, and partition checksum for audit and reproduction.

## Reproduction and evaluation scope

Run from the repository root with new output paths if partitions already exist:

```powershell
python -u scripts/endomondo_process_dataset.py --split-input training-data/model-training/processed/final/planned-workouts.json.gz --test-size 23580 --split-seed 42
```

This is a workout-level context-balanced holdout. A runner may occur in both
partitions, and the split is not chronological. It does not establish performance
on unseen runners or future runs. Measured average HR is retrospective, so its
use in a predictive model still requires an appropriate inference contract.
Fit preprocessing on training data only; reserve testing for final evaluation.
