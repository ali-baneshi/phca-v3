# Preregistered GridWorld selector comparison

## Finding

The configured prediction-scored controller achieved **fewer** first-arrival
successes than geometry on the preregistered task. The learned-minus-geometry
mean was **−5.4000 successes per seed**, with a 95% seed-bootstrap interval of
**[−5.8667, −4.9000]**. The upper bound is below zero, so the decision in the
[preregistration](PREREGISTRATION.md) is lower success for the learned
controller on this task. This is a negative result for the proposed advantage,
not a finding about the predictor's isolated causal effect.

| Selector | Successes / 240 | Timeouts | Violations |
|---|---:|---:|---:|
| Geometry | 212 | 28 | 3,320 entropy |
| Learned | 50 | 190 | 4,747 entropy |
| Random | 22 | 218 | 4,675 entropy |

The secondary random-minus-geometry mean was −6.3333 successes per seed,
with 95% interval [−6.7000, −5.9000]. Each selector used 30 seeds with eight
complete attempts per seed and no censored attempts.

Selector modes across the 6,000 cycles per selector were:

| Selector | Mode | Cycles |
|---|---|---:|
| Geometry | `geometry_frontier` | 2,444 |
| Geometry | `pure_geometry_ablation` | 3,556 |
| Learned | `discrete_explore` | 27 |
| Learned | `prediction_scored` | 1,112 |
| Learned | `rbta_limited_fallback` | 4,861 |
| Random | `uniform_random` | 6,000 |

The timing-independent CLI policy does not check wall-clock time or
time-derived energy. Entropy violations are model-derived resource signals,
not physical safety measurements. Learned decisions combine prediction and
geometry, and 4,861 learned cycles used resource-limited fallbacks. The
comparison cannot attribute the outcome to prediction alone. Intervals
summarize resampling of the paired seed results; these 30 fixed seeds and one
empty simulated grid configuration do not establish general performance.
See [limitations](LIMITATIONS.md), including known experimental library bugs.

## Evidence and environment

The [raw v4 artifact](../results/selector-study/raw.json) has SHA-256
`c166c0a3c8afbb34275944101c63e4982ccf3327205fc458af5d83d1b0defb0f`.
The source and preregistration were committed as
`696e23944265af2adf0bfe423748563d34cd2194` before study data collection.
The 36 active package Python files at that revision have a path-and-content
fingerprint of
`b3aaf960441da2f7ede865a111ba67139fab658e7837d38b8bb40200ce49e5c8`,
using the procedure in [MEASUREMENTS.md](MEASUREMENTS.md).

The two independent runs started at 2026-12-09 10:58:59 UTC and 11:04:33 UTC.
They used CPython 3.12.8, PHCA 0.1.0, NumPy 1.26.4, setuptools 84.2.1,
Linux 6.12.112-1-MANJARO x86_64 with glibc 2.44, and an Intel Core i7-1260P.
NumPy reported OpenBLAS 0.3.23.dev. `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`, `PYTHONHASHSEED=0`, and `MUJOCO_GL=disabled` were set.
The source was imported through `PYTHONPATH=python`; installed PHCA metadata
reported version 0.1.0. Optional Gymnasium 1.0.0 and MuJoCo 3.2.7 were
installed but the GridWorld benchmark did not use them.

The two complete JSON files were byte-identical. A third run from a clean
source export and a fresh virtual environment also reproduced the artifact
byte for byte. All three diagnostic logs were byte-identical, with SHA-256
`c67d69bfaf8ef1b14af67be5cd0f94fa9506b66b1e1736ae6e37defdf930fa26`:
each contained 90 `rbta.estimated_bounds` and 180
`cr.orthogonality.freeze` notices. No non-finite, prediction-failure, or cycle
error diagnostic was found. The notices and entropy violations remain part of
the interpretation; their absence would not prove safety.

Independent validation checked exact configuration, 90 unique seed/selector
rows, finite numeric values, 720 complete attempts, matching paired goal
schedules, first-arrival and timeout accounting, mode and violation totals,
replay, and both paired bootstrap estimates. All checks passed.

## Reproduce

From a checkout containing this results document and the recorded Git commit,
use a disposable Python 3.12.8 environment on the recorded platform. The
commands below install the same core versions and export the recorded source;
`cmp` checks both the repetition and the committed artifact. Exact bytes are
only claimed for the recorded environment, not across platforms or NumPy builds.

```sh
expected="$PWD/results/selector-study/raw.json"
source_dir=$(mktemp -d)
run_dir=$(mktemp -d)
: "${PYTHON312:?Set PYTHON312 to a CPython 3.12.8 executable}"
git archive 696e23944265af2adf0bfe423748563d34cd2194 | tar -x -C "$source_dir"
"$PYTHON312" -m venv "$run_dir/venv"
"$run_dir/venv/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 12, 8)'
"$run_dir/venv/bin/python" -m pip install 'numpy==1.26.4' 'setuptools==84.2.1'
"$run_dir/venv/bin/python" -m pip install --no-build-isolation --no-deps "$source_dir"
(
  cd "$source_dir"
  export PYTHONPATH=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  export PYTHONHASHSEED=0 MUJOCO_GL=disabled
  for name in first repeat; do
    "$run_dir/venv/bin/python" -m phca bench --sizes 10 \
      --seeds 2026121000-2026121029 \
      --selectors geometry,learned,random \
      --cycles 200 --relocate-goal-every 25 \
      --partial-obs-radius 2 --learning on \
      --model-input normal --tie-policy defer \
      --quiet --out "$run_dir/$name.json" > "$run_dir/$name.log" 2>&1
  done
  cmp "$run_dir/first.json" "$run_dir/repeat.json"
  cmp "$run_dir/first.json" "$expected"
  "$run_dir/venv/bin/python" -m phca replay --session "$run_dir/first.json"
)
```

The CLI's `paired_vs_geometry` fields contain the registered mean and
interval. To recalculate them from per-seed successes independently:

```sh
"$run_dir/venv/bin/python" - "$expected" <<'PY'
import json, random, statistics, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    data = json.load(stream)
rows = {(row["seed"], row["selector"]): row for row in data["rows"]}
seeds = sorted(data["config"]["seeds"])
for selector in ("learned", "random"):
    differences = [rows[seed, selector]["successes"] -
                   rows[seed, "geometry"]["successes"] for seed in seeds]
    rng = random.Random(20261202)
    means = sorted(statistics.fmean(differences[rng.randrange(len(seeds))]
                                    for _ in seeds) for _ in range(2000))
    print(selector, round(statistics.fmean(differences), 4),
          [round(means[int(q * 1999)], 4) for q in (0.025, 0.975)])
PY
```

## Verification record

With Python 3.12.8 and the declared development and pinned optional
dependencies, Ruff passed, the full suite passed **411 tests with no skips**,
and both clean and contaminated-tree wheel checks passed at baseline and after
each of the package description, defect disclosures, historical provenance,
preregistration, raw-artifact, and initial findings edits. Golden regeneration
was disabled.

One additional gate after a limitations wording edit failed
`test_cycle_reacher_continuous_step_no_nan`: cycle 16 took 106.55 ms and
reported two resource violations. That direct MuJoCo library path enables
real-time checks. The original failure did not print violation types. Three
isolated reruns passed; a controlled 100 ms action-selection delay separately
produced one TIME and one ENERGY violation, demonstrating the timing
sensitivity. The full gate then passed unchanged. The GridWorld study uses
timing-independent control; this test failure is not a study observation.
