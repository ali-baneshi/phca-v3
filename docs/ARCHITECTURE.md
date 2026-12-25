# Architecture

Status: current synchronous execution; checked against the working tree on 2026-12-25.

`phca.core.cycle.CognitiveCycle.step` runs synchronously:

1. Read and sanitize an environment observation, using the previous value for
   failed sensors. Write sensory and working memory and predict the next state.
2. Choose a goal, update the adaptive regulator and grounding, and run an RBTA
   preflight check. The CLI grid fixes the goal to navigation; the direct
   library builder can still enable the experimental MDIM drives.
3. Select and execute an action. With a known goal, the default grid selector
   uses Manhattan or BFS geometry. With an unknown goal it follows a simple
   frontier based on the observed map. Neither uses candidate model predictions.
4. Calculate prediction error and update the NumPy MLP using its bounded replay
   buffer. Invalid post-action observations are rejected before this step,
   publish an explicit missing error, and leave replay and parameters unchanged.
   `--learning off` disables its weight updates.
5. Check resource bounds again, publish metrics and optional traces, and advance
   the counter. A terminal environment transition resets the environment and
   model episode state.

The learned selector evaluates predicted candidate states together with
confidence and geometric distance. Ties normally defer to the geometric
planner. When an RBTA interrupt limits candidate evaluation, it uses the known
geometric action or a neutral action and records `rbta_limited_fallback`.
The random selector samples an action from a separate seeded stream. Sensor,
entropy and resource overrides can affect these paths.

The CLI uses timing-independent RBTA: it does not enforce wall-clock time or
time-derived energy limits. Formula-based memory estimates, the model's
operation-count energy estimate, available entropy signals and sensor failures
remain checked. The checks are heuristic, not measurements of actual resource
use or a safety guarantee. Direct library builders default to real-time checks.

Pendulum uses a continuous candidate-action selector and requires the optional
Gymnasium extra. The older MuJoCo environment adapter remains experimental.
The removed attention, episodic/consolidation, TSPL, and detector/recovery
paths and their tests are in `attic/`; the cycle retains entropy-triggered
neutral actions. The standalone fallback controller can accept failure events,
but the cycle no longer feeds it detector events. Old numbered diagrams and
specifications are historical, not descriptions of the current cycle.
