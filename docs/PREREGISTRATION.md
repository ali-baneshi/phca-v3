# Preregistration: GridWorld selector comparison

This protocol is prospective: it must be committed before any run using the
study seeds below. The implementation at parent reference commit `334e274`
provides the benchmark; this document changes no executable behavior. Previous
measurements in [MEASUREMENTS.md](MEASUREMENTS.md), including seeds 0–29, and
the smaller pre-study smoke tests are exploratory, not study observations.

## Question and conditions

On the existing 10×10, radius-2 partial-observation GridWorld task, does the
configured prediction-scored `learned` controller achieve more first-arrival
successes per seed than the `geometry` controller? The `random` controller is
a secondary baseline.

Run all three selectors, in the order `geometry,learned,random`, for each
integer seed from 2026121000 through 2026121029 inclusive. Each run has 200
cycles, goal relocation every 25 cycles, learning on, normal model input, and
the `defer` tie policy. The fixed extrinsic navigation goal and the CLI's
timing-independent resource policy are used. The latter omits wall-clock and
time-derived energy checks but retains the other applicable estimated checks.

The grid has no walls and no action slip. Radius 2 remembers walls within a
square and reveals the goal by Manhattan distance; the local 3×3 view remains
visible. For a given seed, all selectors start from the same position and must
have the same recorded goal schedule. Every relocation resets the agent to the
original start; the cognitive cycle and its learning state continue across
attempts. Each 25-cycle interval is a complete attempt. Only its first goal
arrival is a success; an interval with no arrival is a timeout. The cycle
continues after arrival until the next relocation.

The learned controller combines prediction scores with geometric information.
Tied scores may defer to geometry, and resource interrupts may substitute a
geometric or neutral fallback. Therefore the comparison tests these configured
controllers, not the isolated causal contribution of learned prediction.

## Outcomes and analysis

Include all eight attempts per seed, including timeouts, with no seed or
attempt exclusions. The primary value for each seed is the number of learned
successes minus the number of geometry successes. Report the mean of these 30
paired differences and the existing 95% seed-level percentile bootstrap
interval. Use `random.Random(20261202)`, 2,000 resamples of 30 paired
differences with replacement, ascending seed order, and the existing CLI's
sorted resample indices `int(0.025 * 1999)` and `int(0.975 * 1999)`. Report
the mean and interval endpoints rounded to four decimal places, as the CLI
does. Compute random minus geometry in the same way as a secondary comparison.
Also report successes and timeouts, selector-mode counts, and resource
violations for each controller.

If the reported primary interval's lower endpoint is strictly above zero,
the result supports higher success for the configured learned controller on
this task. If its upper endpoint is strictly below zero, report lower success.
Otherwise report an inconclusive comparison. A negative or inconclusive result
is a valid result. The bootstrap summarizes variation among these fixed seeds;
it does not justify generalization beyond this simulated setup or a causal
claim about the predictor. The secondary comparison is descriptive.

## Execution and failure policy

After this protocol is committed, run the following command twice in the same
recorded Python 3.12 and NumPy 1.26.4 environment, using separate temporary
output paths and capturing diagnostics:

```sh
python -m phca bench --sizes 10 \
  --seeds 2026121000-2026121029 \
  --selectors geometry,learned,random \
  --cycles 200 --relocate-goal-every 25 \
  --partial-obs-radius 2 --learning on \
  --model-input normal --tie-policy defer \
  --quiet --out OUTPUT_FILE
```

Before publication, require byte-identical outputs, schema `phca.result.v4`,
90 distinct selector/seed rows, eight complete attempts per row, and matching
attempt-goal lists across selectors for every seed. Verify success, timeout,
goal-event, selector-mode and violation counts; require all present numeric
values and interval endpoints to be finite; check replay; and independently
recalculate the paired means and bootstrap intervals. Record the source and
protocol commit, software and platform, thread settings, artifact checksum,
and diagnostics in the findings.

A failed run, non-finite diagnostic, prediction failure, mismatched schedule,
invalid artifact, or non-identical repeat fails the study gate. Preserve the
evidence and stop; do not select favorable seeds, omit failed attempts, or
silently alter the protocol. After observing study data, any revised analysis
must not be represented as this original prospective test.
