# PHCA-v3 Reproducibility Evidence — 2026-12-25

This document records new measurements from the repaired working tree. They
are not a replacement for, or a retroactive change to, the preregistered
selector study. The historical artifact remains
`results/selector-study/raw.json` with SHA-256
`c166c0a3c8afbb34275944101c63e4982ccf3327205fc458af5d83d1b0defb0f`.

## Documented selector protocol

The following command was run from source revision `7a89dcd` on branch
`codex/phca-v3-integrity-20261225` with a clean working tree:

```sh
OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=1 \
PYTHONHASHSEED=0 \
MUJOCO_GL=disabled \
PYTHONPATH=python \
python -m phca bench \
  --sizes 10 \
  --seeds 2026121000-2026121029 \
  --selectors geometry,learned,random \
  --cycles 200 \
  --relocate-goal-every 25 \
  --partial-obs-radius 2 \
  --learning on \
  --model-input normal \
  --tie-policy defer \
  --quiet \
  --out TEMPORARY_OUTPUT_FILE
```

The output used schema `phca.result.v5`. It contained 30 seeds, three
selectors, 240 complete attempts per selector, and no censored attempts. The
success totals were geometry `212/240`, learned `50/240`, and random `22/240`.
The learned-minus-geometry paired difference was `-5.4000` successes per seed
with the CLI's seed-level bootstrap interval `[-5.8667, -4.9000]`. These are
newly measured results from the repaired source under the stated controls;
they agree with the independently reproduced historical navigation outcomes,
but they are not preregistered evidence.

The temporary artifact SHA-256 was
`3438b1e1b61e198d68b86a1fe680119a38e983083c3ed8ea19aff47841fa2f11`.
The artifact also records the new observability fields: goal-known state at
attempt start, first goal-discovery cycle, position changes, stationary
attempts, neutral-action counts, fallback reasons, prediction-scored decisions
before first arrival, and explicit missing-prediction-error reasons.

## Numerical backend probes

The full protocol process reported:

- CPython `3.14.10` on Linux `x86_64`, an Intel i7-1260P host with 16 logical CPUs.
- NumPy `2.4.6`, SciPy OpenBLAS `0.3.31.188.0`, dynamic architecture, Haswell
  maximum dispatch, and NumPy SIMD baseline `X86_V2` with `X86_V3` available.
- The prescribed thread and hash-seed variables were set for the full run;
  the host environment did not provide a cross-platform guarantee.

For one seed (`2026121000`), changing only the OpenBLAS dispatch variable from
the default to `OPENBLAS_CORETYPE=Haswell` produced byte-identical JSON for all
three selectors. Both artifacts were 17,014 bytes and had SHA-256
`0ebc9d8df02430c60224d5c566bbcc299ae899f74b0a6d9bdd289d9b024a9b6a`.

Changing only the thread setting to `OPENBLAS_NUM_THREADS=2` and
`OMP_NUM_THREADS=2` preserved the navigation outcomes and aggregate counts for
that seed but changed late prediction-error summaries slightly: geometry
`4.982890` to `4.982910`, and learned `0.893224` to `0.893326`. The random
summary was unchanged. This is numerical sensitivity without a meaningfully
different navigation outcome in this probe; it is not evidence of bitwise
cross-platform reproducibility.

The system `python3.12` executable was present as version `3.12.13`, but its
environment had no NumPy installed, so no cross-Python numerical comparison was
claimed from this checkout. The earlier audit's Python 3.12.8 environment was
also incomplete for the full development matrix.

These measurements distinguish byte-identical output, numerically equivalent
summary values under a stated comparison, and behaviorally identical goal
outcomes. No tolerance was chosen after observing a desired result, and no
environment variable is treated as a guarantee of cross-platform bitwise
determinism.

## Exploratory frontier fallback

The learned selector's geometric frontier fallback is now an opt-in
`--frontier-fallback`/`InterventionConfig.frontier_fallback` policy. The default
remains unchanged. It is eligible only when the learned selector has an unknown
goal and RBTA has limited candidate evaluation to one action; it records a
`frontier_fallback` selector mode and `geometry_frontier` fallback reason.
Running the same 30-seed protocol with this flag produced `213/240` successes,
`2,015` frontier-fallback cycles, `2,645` prediction-scored cycles, and `1,308`
neutral RBTA-limited fallback cycles. The v5 artifact SHA-256 was
`dbaa51b88a27fe1391e37d2fa7fba9f8e4bfe330814ca3191090854435a77638`. This
replicates the earlier exploratory count under an explicit library/CLI policy,
but remains post-hoc evidence and is not an implementation target,
preregistered result, safety recommendation, or claim that prediction improves
navigation.
