# Architecture

Status: describes synchronous execution at `f460c0f` and accompanying changes; verified 2026-12-01.

`phca.core.cycle.CognitiveCycle.step` orchestrates the default run:

1. Read and sanitize the observation, retaining prior state on sensor failure.
2. Write sensory and working memory, then predict with the world model.
3. Update motivation, regulation, attention, grounding and the composition
   description; run a resource preflight check.
4. Select an action and step the environment. The default discrete selector uses
   geometry; the optional selector scores candidates using predictions without
   an adaptive confidence or agreement fallback.
5. Calculate prediction error and update learning and episodic memory.
6. Check resource bounds again, run failure detection and recovery, and perform
   scheduled consolidation when permitted.
7. Publish metrics to optional observers, then advance the cycle counter.

The numbered labels in old diagrams are historical labels for substeps, not
evidence that those labels are independent components. The CLI enables the
timing-independent resource policy. Library users who construct a cycle directly
receive real-time checks by default.

Modules under `attic/` are historical and are not installed. The implementation
still contains experimental library paths beyond the supported CLI. See
[limitations](LIMITATIONS.md) before interpreting results.

The cycle exposes synchronous execution only. The only supported continuous
environment is Gymnasium's Pendulum-v1. The
legacy-named `mujoco` extra installs Gymnasium; MuJoCo is not required.
