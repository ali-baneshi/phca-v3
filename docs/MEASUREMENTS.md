# Measurements

These are observations from specific revisions, not general claims about the
architecture. Smoke tests, deterministic regression fixtures, and comparative
experiments answer different questions. Prediction error and goal occupancy do
not establish that a learned predictor improves control.

Unless noted otherwise, the runs below used CPython 3.12.12, NumPy 1.26.4,
Linux x86_64, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, timing-independent
RBTA, 200 cycles and a new goal every 25 cycles. Seeds were 0–29, giving eight
attempts per seed. A success is the first arrival within an attempt; unsuccessful
complete attempts time out. Each selector used the same goal schedule per seed.
The source was run through `PYTHONPATH`, so the package version is `0+unknown`.

The JSON artifacts store configurations, environments, aggregate results and
per-seed attempt goals, outcomes, arrival cycles, selector modes, tie counts and
violation types. They omit nondeterministic timings. Paired intervals in those
artifacts are seed-level bootstrap intervals with 2,000 resamples and seed
20261202; they are conditional on this small simulated task and its controls.

The current result schema is `phca.result.v5`. In addition to the historical
attempt outcome fields, current results record whether the goal was known at
attempt start, first goal discovery, position changes, stationary attempts,
neutral actions, fallback reasons, prediction-scored decisions before first
arrival, and missing prediction-error reasons. The before-arrival count is
reset for each attempt and excludes post-arrival activity.

## M4. 2026-12-25 repaired-tree reproducibility probe

The exact 30-seed, 10×10 protocol described in
`audit/2026-12-25-reproducibility.md` was rerun from source revision `7a89dcd`
with the prescribed single-threaded environment. It produced geometry
`212/240`, learned `50/240`, and random `22/240`, with the learned-minus-
geometry interval `[-5.8667, -4.9000]`. This is newly measured evidence from
the repaired tree, not a new preregistration.

On this x86_64 host, default OpenBLAS dispatch and explicit
`OPENBLAS_CORETYPE=Haswell` produced byte-identical one-seed artifacts. Using
two OpenBLAS/OMP threads changed late prediction-error summaries by small
amounts while leaving that seed's navigation outcomes unchanged. The results
therefore support behavioral reproducibility under the stated controls, not a
claim of bitwise reproducibility across Python, NumPy, BLAS, CPUs, or operating
systems.

## M5. 2026-12-31 observation integrity and dependency gates

Local serial checks, clean `ac5203064ae7c64c6ca202d864b4a0db0ce4e014`,
branch `codex/phca-v3-integrity-20261225`. These are test results, not a
selector experiment or hosted CI run.

| Environment | CPython 3.12.8 passed / skipped | CPython 3.11.14 passed / skipped |
| --- | ---: | ---: |
| Core + development tools | 408 / 15 | 408 / 15 |
| Also Gymnasium 1.0.0 | 432 / 30 | 432 / 30 |
| Also MuJoCo 3.2.7 | 462 / 0 | 462 / 0 |

Core skips include whole modules at collection. With Gymnasium alone, only
the InvertedPendulum and Reacher cases skipped. Each full gate passed the
clean and working-tree wheel checks (42 entries, 36 modules each). Ruff and
the fast gate passed in both core environments.

Reproduction recipe (Bash, uv 0.9.18; use the matching interpreter paths
if there are several builds). Tests loaded the checkout via `PYTHONPATH`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export MUJOCO_GL=disabled PYTHONPATH=python PYTHON=python
for version in 3.12.8 3.11.14; do
  runner=(uv run --no-project --isolated --python "$version"
    --with numpy==1.26.4 --with pytest==8.4.2 --with pytest-mock==3.17.0
    --with pytest-timeout==2.2.0 --with setuptools==84.2.1 --with ruff==0.2.0)
  "${runner[@]}" ruff check python/ scripts/ --no-cache
  "${runner[@]}" ./scripts/gate.sh --fast
  "${runner[@]}" ./scripts/gate.sh
  "${runner[@]}" --with gymnasium==1.0.0 ./scripts/gate.sh
  "${runner[@]}" --with 'gymnasium[mujoco]==1.0.0' --with mujoco==3.2.7 ./scripts/gate.sh
  "${runner[@]}" --with threadpoolctl==3.8.0 python -c 'import numpy as np; np.show_runtime()'
done
```

Host: Linux 6.12.122-1-MANJARO x86_64, glibc 2.44, Intel i7-1260P.
Python builds: `3.12.8 (main, Jan 30 2026, 09:01:21) [GCC 15.2.1 20251112]`
and `3.11.14 (main, Dec 9 2025, 19:02:23) [Clang 21.1.4]`. Separate runtime
probes reported OpenBLAS 0.3.23.dev (pthreads, Haswell, one thread), NumPy
SSE/SSE2/SSE3 baseline, AVX2 and FMA3 available, AVX-512 absent.
`OPENBLAS_CORETYPE` and `NPY_DISABLE_CPU_FEATURES` were unset.

Failures observed before the fixes on the 3.12.8 setup:

- At `e9c7687`, running the new Pendulum tests from `0f5e59a` with
  `python -m pytest -q python/tests/test_pendulum_gymnasium.py` exposed seven
  failures. A NaN injected below the wrapper became a finite learning target;
  infinities and invalid terminal feedback were also learned, a short vector
  scored a goal, strict float32 overflow raised, and an invalid reset succeeded.
  The old test injected **after** conversion and could not detect the bypass.
- Ruff 0.2.0 reported three E402 errors in the old Pendulum tests. The former
  Gymnasium-only CI dependency set lacked pytest. With development tools
  present, the Pendulum MPC test still skipped for missing MuJoCo.
- At `c4cee2f`, injecting the 60 ms sanitizer delay from
  `test_single_perception_overrun_and_recovery` into the original selector
  tests produced 18/20 geometry and 8/10 prediction-scored decisions. The
  overrun and the following cycle selected neutral actions. At `ac52030`,
  both identity tests passed with the delay; separate clock tests assert
  termination, carry-over and recovery under real-time enforcement.

## M6. 2026-12-31 learning rollback and resource enforcement

Started from clean `main` at `8e26e40c49cfc9d3a88c2b1fb433c0f4befc4c63`.
Ran the M5 recipe serially on clean `b9c86a6511630909acfbc17f3964e6bf38dab4d9`
on `codex/phca-p0-integrity-20261231`. The isolated environments resolved
the same versions as M5. Both runtime probes again reported NumPy 1.26.4,
OpenBLAS 0.3.23.dev, Haswell, one thread and the same SIMD features. The
runner checked for the expected presence or absence of each optional package.

| Full local gate | CPython 3.12.8 passed / skipped | CPython 3.11.14 passed / skipped |
| --- | ---: | ---: |
| Core + development tools | 463 / 15 | 463 / 15 |
| Also Gymnasium 1.0.0 | 487 / 30 | 487 / 30 |
| Also MuJoCo 3.2.7 | 517 / 0 | 517 / 0 |

Both core environments passed Ruff and the fast gate. All six full gates
validated both wheel exports (42 entries, 36 modules). The increase of 55
passing tests per environment over M5 comprises 10 model, 43 resource and
two clock cases. These are local regression checks, not selector results.
The historical study artifact still matched the SHA-256 in RESULTS.md.

Failures before each correction, using the 3.12.8 core environment and
`python -m pytest -q` with the indicated test files:

- `python/phca/world_model/tests/test_numerical_integrity.py`: three cases
  failed before `96df945`. Restoring a replay slot alone left changes from
  an aborted training call. The tests compare state and retry against an
  uninterrupted control, including a full ring and a later batch failure.
  Seven more cases failed before `476be57`: finite inputs could overflow
  float32 loss or uncertainty reductions, clipping could hide bad gradients,
  and valid wide values could overflow on storage. The corrected model
  suite ran with runtime warnings treated as errors; eight golden tests passed.
- `python/phca/regulation/tests/test_resource_integrity.py`: 25 failed and
  three passed before `07a562b` (sensor counts, malformed readings and
  caller-mutated bounds). With 15 additional cases, 13 failed and 30 passed
  before `ce092f9`. Inactive nested checks could terminate control, missing
  leaves incurred overhead and a sum of two `1e308` readings leaked infinity
  into a violation. The corrected tests require strict JSON serialization.
- `python/phca/core/tests/test_deterministic_timing.py -k minimal`: both
  cases failed before `35f0dbb`. Minimal regulation skipped the operation
  estimate. In a separate size-5, seed-42 probe with a 0.5 G' energy limit,
  clocks advancing 0 or 60 ms per call yielded estimated energies 0.1 and
  3.0 after warmup and different enforcement actions despite timing-independent
  control. Both clocks then reported 1.9726336 and the same action.
- The first 3.12.8 core gate at `35f0dbb` failed (462 passed, 15 skipped,
  one failed); the matrix was stopped and restarted. The static contract
  searched for literal local variable names in the first branch mentioning
  PARALLEL. At `b9c86a6`, it checks the public enforcement result instead:
  runtimes 1 and 2 give 2.002, energies 3 and 4 give 7.002, with both limits
  exceeded and an interrupt. The separate HPM parser check remains active.

## Package and checkout footprint

On 2026-12-09, the active package comprised 36 Python files and 8,094 physical
lines, including blank lines, comments and docstrings but excluding tests:

```sh
rg --files python/phca -g '*.py' -g '!**/tests/**' -0 | xargs -0 wc -l | tail -1
```

The previous 8,000-line target is therefore not met; the remaining cycle,
resource controls and tests were not cut merely to reach a number. NumPy is
the one mandatory runtime dependency; the development, continuous and MuJoCo
extras are separate. With CPython 3.12.12, `scripts/gate.sh` built matching
clean-export and contaminated-working-tree wheels with 42 entries, including
36 Python modules, and a wheel size of 103,498 bytes. The original baseline
recorded in `audit/current-state.md` had 11,998 package lines and a 54-entry,
151,617-byte wheel; wheel size depends on build inputs and tool versions.

The same day's checkout contained approximately 19.2 MB across tracked and
nonignored untracked files that currently exist, of which approximately
18.2 MB was in `attic/`. The `728c74b` baseline had 60,241,807 tracked bytes.
The following checkout measurement excludes ignored local files, deleted
tracked paths and `.git`; the baseline came from `git ls-tree -r -l 728c74b`.
Counts include archived files and documentation, not only installed code:

```sh
git ls-files -z --cached --others --exclude-standard | python -c '
import os, sys
paths = [os.fsdecode(p) for p in sys.stdin.buffer.read().split(b"\0") if p]
paths = [p for p in paths if os.path.isfile(p)]
for prefix in ("", "attic/"):
    selected = [p for p in paths if p.startswith(prefix)]
    print(prefix or "checkout", len(selected), sum(os.path.getsize(p) for p in selected))
'
```

This reduction includes moving two historical traces out of the checkout,
with their checksums and Git recovery instructions in `attic/README.md`. It
does not reduce the size of Git history or ignored local data. A source export
without the historical revision cannot recover those traces on its own.

## M1. Baseline before the current reference cuts

Source: clean export of `1e9d59022e31742587ad8e2bfee28f36fd83ed2d`;
artifact: `audit/measurements/baseline-1e9d590.json`.

| Size | Geometry | Learned, defer | Random |
|---:|---:|---:|---:|
| 5 | 240/240 | 239/240 | 84/240 |
| 10 | 240/240 | 98/240 | 29/240 |
| 20 | 231/240 | 35/240 | 3/240 |

For the learned selector, `first` gave 71/240 and 14/240 at sizes 5 and 10;
`random` tie-breaking gave 89/240 and 19/240. At size 10 with radius 2,
geometry, learned and random gave 35, 28 and 29 successes respectively. These
historical conditions had important confounds: the random-action stream did
not vary with the run seed, scrambling changed both the pre-action prediction
and candidates, motivation could change the goal drive, and partial-observation
geometry could call the model and see hidden walls. RBTA also affected action
selection. They are not comparable to the corrected reference runs.

For example, recreate the size-10 baseline from an isolated Git export with:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH=python python -m phca bench --sizes 10 \
  --selectors geometry,learned,random --seeds 0-29 --cycles 200 \
  --relocate-goal-every 25 --quiet --out full10.json
```

Use the same command with sizes 5 or 20, add `--partial-obs-radius 2`, or use
`--selectors learned --sizes 5,10 --tie-policy first` (or `random`) for the
other recorded conditions. The artifact records every effective option.

## M2. Interim resource-policy investigation

Artifact: `audit/measurements/pre-correction-v4.json`. Its source fingerprint
was `728be0c543208f2756e6d8c7ed1c86c68b17745f9c4eb8e56774db19c1d23004`.
From a disposable Git export of commit `40f5507`, first apply
`git apply audit/measurements/measured-source.patch`, then apply
`git apply audit/measurements/pre-correction.patch` to reconstruct that source.
The first patch restores the docstrings present at measurement time; the
second restores the three files changed during the resource-policy correction.
Do not apply either patch to a working tree containing user changes.

At size 10, the learned selector with learning on succeeded 94/240 times and
reported 3,863 entropy violations; with learning off it succeeded 226/240
times and reported two violations. The on run reported no tied-score cycles,
and both `first` and `random` tie policies also produced 94/240 successes.
The selector was restricted to candidate index zero after RBTA interrupts,
so these observations cannot isolate the effect of predictor learning or tie
policy. The correction and its tests are described in `docs/DECISIONS.md`.
The interim partial-observation geometry condition was also contaminated by
model scoring, so it is not an independent geometric comparison.

## M3. Corrected reference comparison

Artifact: `audit/measurements/final-reference-v4.json`. At measurement time,
the 36 active package Python files, excluding tests, had source fingerprint
`57fb30f7a6be88f01aba6f37d72ef0049b872a04654f58e00f96f88b6a5b10d1`.
The fingerprint hashes each sorted repository-relative path, a NUL byte and
the file contents in sequence. Three misleading docstrings were corrected
after the runs; the source fingerprint at commit `40f5507` is
`f6c4c22ce5f653aff08cda5bb1c11ecd293234ee304951458a5da6c06c42e14e`.
The checked-in `audit/measurements/measured-source.patch` restores those
docstrings in an export of that commit and reconstructs the measured
fingerprint exactly. For example, from this repository:

```sh
work=$(mktemp -d)
git archive 40f55071ff72f5521495c17281051e2dd4aed936 | tar -x -C "$work"
(cd "$work" && git apply audit/measurements/measured-source.patch)
```

| Condition | Geometry | Learned, defer | Random |
|---|---:|---:|---:|
| 5×5, full observation | 240/240 | 240/240 | 87/240 |
| 10×10, full observation | 240/240 | 240/240 | 33/240 |
| 20×20, full observation | 231/240 | 231/240 | 3/240 |
| 10×10, radius 2 | 210/240 | 44/240 | 33/240 |

The result at 5×5 and 10×10 is saturated: every attempt succeeds for both
geometry and learned. Equality and a `[0, 0]` interval for success difference
do not establish equivalent policies or a benefit from the predictor. The
learned 10×10 full-observation run reported 2,330 RBTA fallback decisions of
6,000 cycles; at 20×20 it reported 4,442. Its remaining prediction-scored
decisions still combine model outputs with geometry. At radius 2, the learned
selector reported 4,827 fallback decisions, and three seeds had no successes.
Its paired difference versus geometry was -5.5333 successes per seed, with a
seed-bootstrap interval of [-5.9667, -5.1] for this task and seed set.

The 10×10 learned control with learning off succeeded 226/240 times and
reported two entropy violations. Scrambling candidate predictions with learning
on gave 240/240 and 1,779 entropy violations. These controls change model and
resource signals as well as action trajectories, so neither comparison
isolates a causal benefit from learned predictions. The recorded full-observation
ties were zero; `first`, `random`, and `defer` therefore have the same 240/240
success count for this condition. Conditional mean arrival times and per-seed
outcomes are in the artifact; averages exclude failed attempts.

Run the eight conditions below from the matching source and software
environment. They write to a new temporary directory; a full 20×20 run is
substantially slower than the small examples.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=python
out=$(mktemp -d)
common=(--seeds 0-29 --cycles 200 --relocate-goal-every 25 --quiet)
for size in 5 10 20; do
  python -m phca bench --sizes "$size" --selectors geometry,learned,random \
    "${common[@]}" --out "$out/full${size}.json"
done
python -m phca bench --sizes 10 --selectors geometry,learned,random \
  --partial-obs-radius 2 "${common[@]}" --out "$out/partial10.json"
python -m phca bench --sizes 10 --selectors learned --learning off \
  "${common[@]}" --out "$out/frozen10.json"
python -m phca bench --sizes 10 --selectors learned --model-input scrambled \
  "${common[@]}" --out "$out/scrambled10.json"
for policy in first random; do
  python -m phca bench --sizes 10 --selectors learned --tie-policy "$policy" \
    "${common[@]}" --out "$out/${policy}tie10.json"
done
```

To check the fingerprint, run the following Python from the disposable export:

```python
import hashlib, pathlib
root = pathlib.Path.cwd()
files = sorted(path.relative_to(root).as_posix()
               for path in (root / "python/phca").rglob("*.py")
               if "tests" not in path.relative_to(root).parts)
digest = hashlib.sha256()
for name in files:
    digest.update(name.encode() + b"\0" + (root / name).read_bytes())
print(len(files), digest.hexdigest())
```

## Historical decision claims

D-156 used the archived `attic/logs/causal_eval_10x10_l2.json`: 15 seeds,
200 cycles and a noisy, delayed, partially observed dynamic-obstacle task.
Its `goal_rate` measured the fraction of cycles on the goal, not the fraction
of independent goal attempts. D-159 subsequently attributed the reported
collapse to an RBTA bound-scaling defect and did not validate the original
causal explanation. D-161 used the same occupancy-style outcome in a later
30-seed comparison and was revised again. See `attic/docs/DECISIONS.md` and
the archived harness `attic/scripts/phca_causal_eval.py`. That harness depends
on archived components and its old results cannot be regenerated by the
current CLI or used as evidence for its present selectors.
