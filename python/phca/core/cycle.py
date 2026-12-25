"""Synchronous observation, prediction, action and learning cycle."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np

from phca.logging import logger, _log
from phca.config import (
    ASIStatus,
    GoalVector,
    ResourceBounds,
    StateVector,
    DEFAULT_MODULE_BOUNDS,
    ContinuousSpace,
)
from phca.asi.sanitizer import ASISanitizer
from phca.resilience.fallback_controller import FallbackController
from phca.memory.m1_sensory import M1SensoryBuffer
from phca.memory.m2_working import M2WorkingMemory
from phca.world_model.mlp import (
    WorldModelMLP,
    estimate_mlp_memory_bytes,
    grid_rbta_bounds,
    grid_scale,
    scaled_time_bound,
)

from phca.prediction.engine import PredictionEngine
from phca.prediction.error_unit import PredictionErrorUnit
from phca.regulation.rbta_enforcer import EnforcerAction, RBTAEnforcer
from phca.motivation.mdim import MDIM
from phca.regulation.pid_controller import AdaptiveParameterController
from phca.hpm.parser import HPMValidator
from phca.environments.grid_world import GridWorld
from phca.environments.protocol import EnvironmentProtocol, validate_environment
from phca.asi.adapter import GroundingAdapter
from phca.evaluation.interventions import (
    DESYNC_STAGE_ORDER,
    TIE_TOLERANCE,
    InterventionConfig,
)
from phca.evaluation.trace import TraceCollector


class CycleObserver(Protocol):
    """Anything that wants a per-cycle callback.

    ``on_cycle`` runs after metrics are recorded for a completed cycle. It
    receives the live cycle and the cycle's metrics; it must not mutate them.
    Exceptions raised by observers propagate to the caller.
    """

    def on_cycle(self, cycle: "CognitiveCycle", metrics: "CycleMetrics") -> None: ...


# AF-005: Normalisation factor for FLOP-based energy signals.
# ~120M FLOPs (MLP forward+backward at h=128, bs=64, ts=8) → energy ≈ 1.0.
# Constant set at 60M to keep legacy energy values stable; the [0.1, 10.0]
# clamp bounds the range regardless.  The 30M/bs=32/ts=4 comment in the
# original was stale — default batch_size went to 64 and train_steps to 8
# in D-092 (Phase 5).
ENERGY_NORM_FLOPS = 60_000_000.0

STEADY_STATE_GPRIME_ERROR_THRESHOLD = 1.5
STEADY_STATE_GPRIME_SKIP_MOD = 2
# Consecutive ASI SENSOR_FAILURE cycles before forcing neutral action.
ASI_STALE_SAFE_THRESHOLD = 3


@dataclass
class CycleMetrics:
    """Metrics collected per cognitive cycle."""
    cycle_id: int = 0
    latency_ms: float = 0.0
    prediction_error: Optional[float] = None
    prediction_error_status: str = "missing"
    prediction_error_reason: Optional[str] = None
    prediction_confidence: float = 0.0  # epistemic (MC dropout)
    prediction_quality: float = 1.0  # post-PEU accuracy proxy in [0.01, 1]
    display_confidence: float = 0.0  # min(epistemic, quality) for Observatory chrome
    rbta_action: str = "CONTINUE"
    violations_count: int = 0
    violations_by_type: Dict[str, int] = field(default_factory=dict)
    goal_reached: bool = False
    action_taken: int = -1
    action_name: str = ""
    module_timings: Dict[str, float] = field(default_factory=dict)
    # Dashboard-specific fields (populated in step() for live monitoring)
    drive_id: int = 1
    episode_count: int = 0  # env episode index (increments on terminal reset)
    failure_events: List[str] = field(default_factory=list)
    emergency_active: bool = False
    emergency_entropy: float = 0.0


class CognitiveCycle:
    """Synchronous cognitive-cycle orchestrator.

    Sanitizes observations, predicts, regulates, acts, learns, and checks bounds.

    Discrete GridWorld default action selection is pure geometry
    (``disable_blended_scorer=True``); continuous MPC remains prediction-scored.
    """

    def __init__(
        self,
        sanitizer: ASISanitizer,
        m1: M1SensoryBuffer,
        m2: M2WorkingMemory,
        gprime: WorldModelMLP,
        engine: PredictionEngine,
        peu: PredictionErrorUnit,
        rbta: RBTAEnforcer,
        mdim: MDIM,
        adaptive_controller: AdaptiveParameterController,
        hpm_validator: HPMValidator,
        env: EnvironmentProtocol,
        state_dim: int,
        rbta_bounds: Optional[Dict[str, ResourceBounds]] = None,
        observers: Optional[Sequence[CycleObserver]] = None,
        interventions: Optional[InterventionConfig] = None,
        trace_collector: Optional[TraceCollector] = None,
        clock: Optional[Callable[[], float]] = None,
        seed: int = 0,
    ):
        self.sanitizer = sanitizer
        self.m1 = m1
        self.m2 = m2
        self.gprime = gprime
        self.engine = engine
        self.peu = peu
        self.rbta = rbta
        self.mdim = mdim
        self.adaptive_controller = adaptive_controller
        self.hpm_validator = hpm_validator
        self.env = env
        self.state_dim = state_dim

        self.rbta_bounds = rbta_bounds or DEFAULT_MODULE_BOUNDS.copy()

        self.cycle_count: int = 0
        self._run_seed = seed
        self.observers: List[CycleObserver] = list(observers or ())
        self.interventions = interventions or InterventionConfig()
        self.trace_collector = trace_collector
        self._clock = clock or time.perf_counter

        self.current_state: Optional[StateVector] = None
        self.current_goal: GoalVector = GoalVector(
            drive_id=1, target_state=None, tolerance=0.1,
            creation_cycle=0, priority=1.0,
        )
        self.last_action: np.ndarray = np.zeros(env.action_space_size, dtype=np.float32)
        self.last_prediction: Optional[StateVector] = None
        self.last_violations: list = []
        self.last_action_rationale: dict = {}
        self.last_candidate_scores: list = []
        self.sensor_failure_count: int = 0
        self.asi_failure_limit: int = self.sanitizer.asi_failure_limit
        self._asi_stale_safe_mode: bool = False
        self._asi_stale_anomaly_emitted: bool = False

        # Phase 6 / A2: action-space branch. Validate once at construction.
        self.action_space = validate_environment(env)
        self._is_continuous: bool = isinstance(self.action_space, ContinuousSpace)

        self.runtime_log: Dict[str, float] = {}
        self.memory_log: Dict[str, float] = {}
        self.energy_log: Dict[str, float] = {}
        self.belief_entropies: Dict[str, float] = {}

        self.metrics_history: List[CycleMetrics] = []

        # Cached Φ (gradient-norm criticality) from the most recent backward pass.
        # Initialised at 0.5 (neutral) — only the MLP updates this via
        # _update_phi_from_gradient; discrete/Gaussian G' stay at neutral.
        self._cached_phi: float = 0.5
        # Exposed error volatility for observers and traces.
        self.last_error_volatility: float = 0.0

        # C3 fix: unified FLOP-based energy signal for D5 and RBTA
        self._cycle_flops: float = 0.0

        # Attention weights for modulating G'.learn() (Issue #4 fix)
        self._attention_weights: np.ndarray = np.ones(self.state_dim, dtype=np.float32)

        # P0: pre-action planning state (MDIM before action, facts → wall map)
        self._last_prediction_error: Optional[float] = None
        self._invalid_transition_count: int = 0
        self._post_action_safe_mode: bool = False
        self._last_goal_pos: Optional[tuple] = None
        self._goal_switch_cooldown: int = 0
        self._relevant_facts: list = []
        self._task_lock: bool = False

        self._env_goal_relocated: bool = False
        self._episode_index: int = 0
        self._at_goal_dwell: int = 0

        # Emergency fallback controller (high-entropy instinctive behavior)
        self._fallback_controller = FallbackController()

        # Adaptive grounding level (Blind Spot 3)
        self._grounding_adapter: GroundingAdapter = GroundingAdapter()

        # RBTA enforcement carry-forward (P1-01): prior cycle action shapes next cycle.
        self._rbta_carry_action: EnforcerAction = EnforcerAction.CONTINUE
        self._rbta_skip_feedback: bool = False
        self._rbta_action_candidate_limit: Optional[int] = None
        self._last_step_reward: float = 0.0

        # World-model integrity / learning effectiveness (honesty flags)
        self.gprime_modeled_dims: int = state_dim
        self.gprime_coverage_ratio: float = 1.0
        self._refresh_gprime_coverage()

        # Learning efficiency counters (Scenario 1)
        self._cache_hit: int = 0
        self._cache_miss: int = 0
        self._zero_hit_windows: int = 0
        self._last_efficiency_log_cycle: int = 0
        self._last_hits_at_log: int = 0

        # D-165: one-shot warning that energy/memory/entropy bounds are estimated
        self._warned_estimated_bounds: bool = False

        _log(logger, "info", "cycle.init", state_dim=state_dim, grid_size=getattr(env, "size", 0))

    def run(self, n_cycles: int = 1000) -> Dict[str, Any]:
        """Run ``n_cycles`` cognitive cycles sequentially and summarize them."""
        for _ in range(n_cycles):
            self.step()

        if not self.metrics_history:
            return {
                "total_cycles": 0, "avg_latency_ms": 0.0,
                "total_violations": 0, "avg_prediction_error": 0.0,
                "goals_reached": 0,
            }

        errors = [
            float(m.prediction_error) for m in self.metrics_history
            if m.prediction_error is not None and np.isfinite(m.prediction_error)
        ]
        latencies = [m.latency_ms for m in self.metrics_history]

        return {
            "total_cycles": len(self.metrics_history),
            "avg_latency_ms": float(np.mean(latencies)),
            "median_latency_ms": float(np.median(latencies)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "total_violations": sum(m.violations_count for m in self.metrics_history),
            "avg_prediction_error": float(np.mean(errors)) if errors else None,
            "median_prediction_error": float(np.median(errors)) if errors else None,
            "prediction_error_missing": len(self.metrics_history) - len(errors),
            "early_errors": [m.prediction_error for m in self.metrics_history[:10]],
            "late_errors": [m.prediction_error for m in self.metrics_history[-10:]],
            "goals_reached": sum(m.goal_reached for m in self.metrics_history),
            "actions_taken": [m.action_name for m in self.metrics_history],
        }

    def step(self) -> CycleMetrics:
        """Execute a single cognitive cycle."""
        t_start = self._clock()
        metrics = CycleMetrics(cycle_id=self.cycle_count)

        try:
            # Per-cycle RBTA enforcement flags (reset; carry-forward applied below).
            self._rbta_skip_feedback = False
            self._rbta_action_candidate_limit = None
            if self._rbta_carry_action == EnforcerAction.TERMINATE:
                self._rbta_skip_feedback = True
            elif self._rbta_carry_action == EnforcerAction.INTERRUPT:
                self._rbta_action_candidate_limit = 1

            # Phase A: Perception + Prediction + Regulation
            hpm_spec = self._run_perception_cycle(metrics)

            # Phase B: Action selection + environment step
            t_action = self._clock()
            force_safe = (
                self._rbta_skip_feedback
                or self._asi_stale_safe_mode
                or self._post_action_safe_mode
            )
            if force_safe:
                action = self._neutral_action()
                self.last_candidate_scores = []
                safe_reason = (
                    "asi_stale_safe" if self._asi_stale_safe_mode and not self._rbta_skip_feedback
                    else "post_action_invalid_safe" if self._post_action_safe_mode
                    else "rbta_safe"
                )
                self.last_action_rationale = self._finalize_action_rationale({
                    "explored": False,
                    "eps": 0.0,
                    "goal_id": int(self.current_goal.drive_id) if self.current_goal else 1,
                    "continuous": bool(self._is_continuous),
                    "best_score": None,
                    "k_candidates": 1,
                    "chosen_idx": (
                        None if self._is_continuous else int(action)
                    ),
                    "task_lock": bool(self._task_lock),
                    "rbta_safe_mode": bool(self._rbta_skip_feedback),
                    "asi_stale_safe_mode": bool(self._asi_stale_safe_mode),
                    "post_action_safe_mode": bool(self._post_action_safe_mode),
                    "selector_mode": (
                        "continuous_safe_mode" if self._is_continuous else "discrete_safe_mode"
                    ),
                    "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
                }, decision_reason=safe_reason)
            else:
                action = self._select_action()
            metrics.module_timings["action_selection"] = (
                self._clock() - t_action
            ) * 1000

            step_reward = 0.0
            t_env = self._clock()
            if self._is_continuous:
                action_vec_step = np.asarray(action, dtype=np.float32)
                obs, step_reward, terminal, info = self.env.step(action_vec_step)
            else:
                obs, step_reward, terminal, info = self.env.step(action)
            self._last_step_reward = float(step_reward)
            metrics.module_timings["env_step"] = (self._clock() - t_env) * 1000

            # Phase C: Learning and action tracking
            self._run_learning_phase(metrics, action, obs, info,
                                     action_vec_step if self._is_continuous else None)

            if terminal:
                self.env.reset()
                self.gprime.reset()
                self.sanitizer.reset()  # clear stale precision across episode boundaries (N6)
                self._grounding_adapter.reset()
                self._last_goal_pos = None
                self._goal_switch_cooldown = 0
                self._episode_index += 1
                self._at_goal_dwell = 0

            # Step 14: RBTA enforcement
            t6 = self._clock()
            # Compute total cycle latency BEFORE check_cycle so composition tree's CYCLE
            # leaf reads the correct total time (was being set AFTER check_cycle — P0-B fix)
            metrics.latency_ms = (self._clock() - t_start) * 1000
            self._collect_runtime_log(metrics)
            self.runtime_log["CYCLE"] = metrics.latency_ms / 1000.0
            # Compute composite bounds from HPM validator using actual module timings
            # Replaces hardcoded 200ms/500ms with structure-aware computed bounds
            hpm_bounds = self.hpm_validator.compute_bounds(hpm_spec, self.runtime_log)
            reg_b_time, reg_b_energy = self._scaled_hpm_composite_bounds(hpm_bounds)
            # Build composition tree reflecting the 21-step cycle's structure
            # with full three-dimensional bounds (B_time, B_energy) per A1 fix.
            composition_tree = self._build_full_composition_tree(reg_b_time, reg_b_energy)
            violations, enforcer_action = self.rbta.check_cycle(
                runtime_log=self.runtime_log,
                memory_log=self.memory_log,
                energy_log=self.energy_log,
                belief_entropies=self.belief_entropies,
                sensor_failure_count=self.sensor_failure_count,
                asi_failure_limit=self.asi_failure_limit,
                composition_tree=composition_tree,
                warmup=(self.cycle_count == 0),
            )
            metrics.rbta_action = enforcer_action.name
            metrics.violations_count = len(violations)
            metrics.violations_by_type = {}
            for v in violations:
                metrics.violations_by_type[v.bound_type] = metrics.violations_by_type.get(v.bound_type, 0) + 1
            self.last_violations = violations
            metrics.module_timings["rbta"] = (self._clock() - t6) * 1000
            self._rbta_carry_action = enforcer_action
            metrics.emergency_active = self._fallback_controller.active()
            metrics.emergency_entropy = self._fallback_controller.smoothed_entropy

            # Step 15: publish only a completed-cycle snapshot. RBTA has already
            # consumed its pre-enforcement runtime above; UI/report latency and
            # resource logs include final bookkeeping.
            metrics.latency_ms = (self._clock() - t_start) * 1000
            self._collect_runtime_log(metrics)
            self.runtime_log["CYCLE"] = metrics.latency_ms / 1000.0
            metrics.drive_id = self.current_goal.drive_id if self.current_goal else 1
            metrics.episode_count = int(self._episode_index)
            self.metrics_history.append(metrics)
            for observer in self.observers:
                observer.on_cycle(self, metrics)
            if self.trace_collector is not None:
                self.trace_collector.record(
                    cycle_id=self.cycle_count,
                    action=metrics.action_taken,
                    reward=self._last_step_reward,
                    prediction_error=metrics.prediction_error,
                    prediction_error_status=metrics.prediction_error_status,
                    prediction_error_reason=metrics.prediction_error_reason,
                    prediction_confidence=metrics.prediction_confidence,
                    goal_drive=metrics.drive_id,
                    rbta_action=metrics.rbta_action,
                    violations=metrics.violations_count,
                    latency_ms=metrics.latency_ms,
                    goal_reached=metrics.goal_reached,
                    module_timings=dict(metrics.module_timings),
                    attention_weights=None,
                    env_goal_relocated=self._env_goal_relocated,
                    action_rationale=self.last_action_rationale,
                    candidate_scores=self.last_candidate_scores,
                )
                self._env_goal_relocated = False
            if len(self.metrics_history) > 5000:
                self.metrics_history = self.metrics_history[-5000:]

            # Step 19: Increment cycle counter + anneal PER beta
            self.cycle_count += 1

        except Exception as e:
            _log(logger, "error", "cycle.step.error", cycle=self.cycle_count, error=str(e))
            self.cycle_count += 1
            raise

        return metrics

    def _run_perception_cycle(self, metrics: CycleMetrics) -> dict:
        """Steps 0-1 (ASI → M1/M2) + Steps 2-4 (prediction) + Steps 8-13 (regulation).

        Returns the ``hpm_spec`` dict for downstream RBTA enforcement.
        """
        # Step 0: ASI sanitization
        t0 = self._clock()
        raw_obs = self.env.get_observation()
        clean_state, status = self.sanitizer.sanitize(raw_obs)
        metrics.module_timings["sanitize"] = (self._clock() - t0) * 1000

        if status == ASIStatus.SENSOR_FAILURE:
            self.sensor_failure_count += 1
            # Keep stale current_state; after threshold force neutral action.
            self._asi_stale_safe_mode = (
                self.sensor_failure_count >= ASI_STALE_SAFE_THRESHOLD
            )
            metrics.failure_events.append("asi_sensor_failure_stale_state")
            if not self._asi_stale_anomaly_emitted:
                self._asi_stale_anomaly_emitted = True
                _log(
                    logger, "warning", "asi.sensor_failure_stale_state",
                    sensor_failure_count=self.sensor_failure_count,
                    safe_mode=self._asi_stale_safe_mode,
                    threshold=ASI_STALE_SAFE_THRESHOLD,
                )
        else:
            self.current_state = clean_state
            self.sensor_failure_count = 0
            self._asi_stale_safe_mode = False
            self._asi_stale_anomaly_emitted = False

        # Update adaptive grounding level after prediction (confidence available)
        # Grounding level flows through StateVector.grounding_level downstream

        # Step 1: State → M2 Working Memory
        t1 = self._clock()
        if self.current_state is not None and self.interventions.enable_m2:
            self.m2.write(self.current_state, salience=1.0)
            self.m1.write(self.current_state)
        metrics.module_timings["memory_write"] = (self._clock() - t1) * 1000

        desync = (
            self.interventions.stage_order is not None
            and list(self.interventions.stage_order) == DESYNC_STAGE_ORDER
        )

        # ── Steps 2-4: Prediction phase ────────────────────────
        def _run_prediction_phase() -> None:
            t2 = self._clock()
            if self.current_state is not None and self.interventions.enable_prediction:
                try:
                    predicted, confidence = self.engine.predict(
                        self.current_state, horizon=1,
                    )
                except ValueError as exc:
                    _log(logger, "warning", "cycle.prediction.invalid_output", error=str(exc))
                    metrics.failure_events.append("invalid_prediction_output")
                    predicted = StateVector(
                        values=self.current_state.values.copy(),
                        precision=np.ones_like(self.current_state.precision) * 0.01,
                        timestamp=float(self.cycle_count),
                    )
                    confidence = 0.0
                if not np.all(np.isfinite(predicted.values)):
                    _log(logger, "warning", "cycle.prediction.invalid_output",
                         fallback="identity")
                    metrics.failure_events.append("invalid_prediction_output")
                    predicted = StateVector(
                        values=self.current_state.values.copy(),
                        precision=np.ones_like(self.current_state.precision) * 0.01,
                        timestamp=predicted.timestamp,
                    )
                    confidence = 0.0
                if self.interventions.prediction_mode == "zero":
                    predicted = StateVector(
                        values=np.zeros_like(self.current_state.values),
                        precision=np.ones_like(self.current_state.precision) * 0.01,
                        timestamp=predicted.timestamp,
                    )
                    confidence = 0.0
                elif self.interventions.prediction_mode == "scramble":
                    perm = self._cycle_rng(int(self.cycle_count) * 1009 + 5).permutation(
                        len(predicted.values)
                    )
                    predicted = StateVector(
                        values=predicted.values[perm],
                        precision=predicted.precision,
                        timestamp=predicted.timestamp,
                    )
                    confidence *= 0.5
                self.last_prediction = predicted
                metrics.prediction_confidence = confidence
            elif self.current_state is not None:
                self.last_prediction = StateVector(
                    values=self.current_state.values.copy(),
                    precision=self.current_state.precision.copy(),
                    timestamp=float(self.cycle_count),
                )
                metrics.prediction_confidence = 0.0
            metrics.module_timings["prediction"] = (self._clock() - t2) * 1000

        # ── Steps 8-13: Regulation phase ───────────────────────
        hpm_spec: Dict[str, Any] = {}

        def _run_regulation_phase() -> None:
            nonlocal hpm_spec
            if self.interventions.minimal_cycle:
                self.current_goal = GoalVector(
                    drive_id=1, target_state=None, tolerance=0.1,
                    creation_cycle=self.cycle_count, priority=1.0,
                )
                self._attention_weights = np.ones(self.state_dim, dtype=np.float32)
                self._relevant_facts = []
                metrics.module_timings["mdim"] = 0.0
                metrics.module_timings["cr"] = 0.0
                hpm_spec = {"type": "SEQUENCE", "id": "minimal_cycle", "children": ["ACTION"]}
                metrics.module_timings["hpm"] = 0.0
                return

            t_mdim = self._clock()
            error_volatility = self._compute_phi_criticality()
            self.last_error_volatility = error_volatility
            empowerment = self._estimate_empowerment()

            self._relevant_facts = []
            fact_confidence_mean = 0.0
            fact_count = 0

            env_goal_pos = self.env.get_goal_position()
            goal_switch_boost = False
            if env_goal_pos is not None:
                if (
                    self._last_goal_pos is not None
                    and tuple(env_goal_pos) != tuple(self._last_goal_pos)
                ):
                    goal_switch_boost = True
                    self._goal_switch_cooldown = 15
                self._last_goal_pos = tuple(env_goal_pos)
            if self._goal_switch_cooldown > 0:
                goal_switch_boost = True
                self._goal_switch_cooldown -= 1

            self._task_lock = env_goal_pos is not None
            if self.interventions.disable_task_lock:
                self._task_lock = False
            self._cycle_flops = self._compute_cycle_flops()
            if self._cycle_flops > 0:
                energy_cost = max(0.01, min(1.0, self._cycle_flops / ENERGY_NORM_FLOPS))
            else:
                energy_cost = max(0.01, min(1.0, (self._clock() - t_mdim) * 2.0))
            model_entropy = self._epistemic_entropy()

            if self.interventions.enable_mdim:
                # MDIM runs before this cycle's PEU. Use the previous completed
                # error, with an explicit zero initialization on the first cycle.
                previous_prediction_error = (
                    self._last_prediction_error
                    if self._last_prediction_error is not None
                    else 0.0
                )
                mdim_context = {
                    "prediction_error": previous_prediction_error,
                    "prediction_error_available": self._last_prediction_error is not None,
                    "error_volatility": error_volatility,
                    "model_entropy": model_entropy,
                    "energy_cost": energy_cost,
                    "empowerment": empowerment,
                    "fact_confidence_mean": fact_confidence_mean,
                    "fact_count": fact_count,
                    "env_goal_pos": env_goal_pos,
                    "size": getattr(self.env, "size", 0),
                    "goal_switch_boost": goal_switch_boost,
                }
                self.current_goal = self.mdim.generate_goal(mdim_context)
            else:
                self.current_goal = GoalVector(
                    drive_id=1, target_state=None, tolerance=0.1,
                    creation_cycle=self.cycle_count, priority=1.0,
                )
            metrics.module_timings["mdim"] = (self._clock() - t_mdim) * 1000

            t_cr = self._clock()
            if self.interventions.enable_apc:
                T, _, _ = self.adaptive_controller.regulate(error_volatility)
                self.mdim.temperature = T
            metrics.module_timings["cr"] = (self._clock() - t_cr) * 1000

            t_hpm = self._clock()
            hpm_spec = self._build_hpm_spec()
            metrics.module_timings["hpm"] = (self._clock() - t_hpm) * 1000

        if desync:
            _run_regulation_phase()
            _run_prediction_phase()
        else:
            _run_prediction_phase()
            _run_regulation_phase()

        # Update adaptive grounding level (after prediction confidence is available)
        grounding_level = self._grounding_adapter.update(
            self.sensor_failure_count, metrics.prediction_confidence,
        )
        if self.current_state is not None:
            self.current_state.grounding_level = grounding_level

        # RBTA preflight: same-cycle TERMINATE/INTERRUPT before expensive action/feedback.
        preflight_action = self._rbta_preflight_check(metrics, hpm_spec)
        if preflight_action == EnforcerAction.TERMINATE:
            self._rbta_skip_feedback = True
        elif preflight_action == EnforcerAction.INTERRUPT:
            self._rbta_action_candidate_limit = 1

        return hpm_spec

    def _run_learning_phase(
        self,
        metrics: CycleMetrics,
        action: int | np.ndarray,
        obs: np.ndarray,
        info: dict,
        action_vec_step: np.ndarray | None,
        *,
        state_before: StateVector | None = None,
        action_rationale: dict | None = None,
        skip_feedback: bool | None = None,
    ) -> None:
        """Compute prediction error, update the predictor, and track the action.

        Called after ``env.step()`` returns.  ``action_vec_step`` is the
        raw action vector for continuous spaces (``None`` for discrete).
        """
        # ── Action tracking (runs every cycle, even when feedback is skipped) ──
        if self._is_continuous and action_vec_step is not None:
            self.last_action = action_vec_step.copy()
            self.engine.update_action(self.last_action)
            metrics.action_taken = -1
            metrics.action_name = "continuous"
        else:
            self.last_action = np.zeros(self.env.action_space_size, dtype=np.float32)
            self.last_action[action] = 1.0
            self.engine.update_action(self.last_action)
            metrics.action_taken = int(action) if isinstance(action, (int, np.integer)) else -1
            action_names = self.env.get_action_names()
            metrics.action_name = action_names[int(action)] if 0 <= int(action) < len(action_names) else f"#{int(action)}"
        metrics.goal_reached = info.get("goal_reached", False)

        learning_state = (
            state_before if state_before is not None else self.current_state
        )
        effective_skip_feedback = (
            self._rbta_skip_feedback if skip_feedback is None else skip_feedback
        )
        if action_rationale is not None:
            self.last_action_rationale = copy.deepcopy(action_rationale)

        if learning_state is None:
            self._mark_prediction_error_missing(metrics, "missing_learning_state")
            return

        # Build action vector for learning
        if self._is_continuous:
            action_vec = action_vec_step
        else:
            action_vec = np.zeros(self.env.action_space_size, dtype=np.float32)
            action_vec[action] = 1.0

        next_state, invalid_reason = self._validated_transition_state(obs)
        if next_state is None:
            self._invalid_transition_count += 1
            self._post_action_safe_mode = self._invalid_transition_count >= ASI_STALE_SAFE_THRESHOLD
            self._mark_prediction_error_missing(metrics, invalid_reason or "invalid_observation")
            metrics.failure_events.append("invalid_post_action_observation")
            _log(
                logger, "warning", "cycle.learning.invalid_post_action_observation",
                reason=invalid_reason,
                consecutive_failures=self._invalid_transition_count,
                safe_mode=self._post_action_safe_mode,
            )
            return

        self._invalid_transition_count = 0
        self._post_action_safe_mode = False

        if effective_skip_feedback:
            self._mark_prediction_error_missing(metrics, "resource_feedback_skipped")
            metrics.failure_events.append("prediction_feedback_skipped")
            return

        # Step 5-6: PEU — actual next_state vs prediction conditioned on action_vec
        try:
            corrected_prediction, corrected_conf = self.gprime.predict(
                learning_state, action_vec
            )
        except (TypeError, ValueError) as exc:
            self._mark_prediction_error_missing(metrics, "invalid_prediction_output")
            metrics.failure_events.append("invalid_prediction_output")
            _log(logger, "warning", "cycle.learning.invalid_prediction_output", error=str(exc))
            return
        t3 = self._clock()
        try:
            error = self.peu.compute_precision_weighted(
                next_state, corrected_prediction, next_state.precision
            )
        except (TypeError, ValueError, FloatingPointError) as exc:
            self._mark_prediction_error_missing(metrics, "invalid_prediction_error")
            metrics.failure_events.append("invalid_prediction_error")
            _log(logger, "warning", "cycle.learning.invalid_prediction_error", error=str(exc))
            return
        if not np.isfinite(error):
            self._mark_prediction_error_missing(metrics, "nonfinite_prediction_error")
            metrics.failure_events.append("invalid_prediction_error")
            _log(logger, "warning", "cycle.learning.invalid_prediction_error", error=error)
            return
        metrics.prediction_error_status = "measured"
        metrics.prediction_error_reason = None
        metrics.prediction_error = error
        if corrected_conf > metrics.prediction_confidence:
            metrics.prediction_confidence = corrected_conf
        # Observatory honesty: quality from realised PE (available after PEU).
        # scale=0.01 → PE≈3 on sd=309 → norm≈1 → quality≈0.37 (not saturated).
        pe_scale = max(float(self.state_dim) * 0.01, 1.0)
        peu_norm = float(error) / pe_scale
        metrics.prediction_quality = float(np.clip(np.exp(-peu_norm), 0.01, 1.0))
        metrics.display_confidence = float(min(
            float(metrics.prediction_confidence or 0.0),
            float(metrics.prediction_quality),
        ))
        metrics.module_timings["peu"] = (self._clock() - t3) * 1000

        # LEARN: update G' with observed transition
        t_glearn = self._clock()
        if self.interventions.enable_gprime_learn:
            if not self._should_skip_gprime_learn(metrics):
                try:
                    self.gprime.learn(
                        learning_state, action_vec, next_state,
                        error=metrics.prediction_error,
                    )
                except (TypeError, ValueError, FloatingPointError) as exc:
                    self._mark_prediction_error_missing(metrics, "model_update_rejected")
                    metrics.failure_events.append("invalid_learning_update")
                    _log(logger, "warning", "cycle.learning.update_rejected", error=str(exc))
                    return
                self._update_phi_from_gradient()
        metrics.module_timings["gprime_learn"] = (self._clock() - t_glearn) * 1000

        self._last_prediction_error = metrics.prediction_error

    def _mark_prediction_error_missing(self, metrics: CycleMetrics, reason: str) -> None:
        metrics.prediction_error = None
        metrics.prediction_error_status = "missing"
        metrics.prediction_error_reason = reason
        metrics.prediction_quality = 0.0
        metrics.display_confidence = 0.0

    def _validated_transition_state(
        self, obs: np.ndarray,
    ) -> tuple[StateVector | None, str | None]:
        try:
            raw = np.asarray(obs)
        except (TypeError, ValueError):
            return None, "unconvertible_observation"
        if raw.shape != (self.state_dim,):
            return None, "unexpected_observation_shape"
        try:
            if not np.all(np.isfinite(raw)):
                return None, "nonfinite_observation"
            with np.errstate(over="ignore", invalid="ignore"):
                values = np.asarray(raw, dtype=np.float32).copy()
        except (TypeError, ValueError, OverflowError):
            return None, "observation_conversion_failed"
        if not np.all(np.isfinite(values)):
            return None, "float32_overflow"
        return StateVector(
            values=values,
            precision=np.ones(self.state_dim, dtype=np.float32),
            timestamp=float(self.cycle_count),
        ), None

    def _should_skip_gprime_learn(self, metrics: CycleMetrics) -> bool:
        """Throttle replay-only G' learning once the model is in steady state."""
        if not isinstance(self.gprime, WorldModelMLP):
            return False
        if self.cycle_count < 64:
            return False
        if metrics.prediction_error > STEADY_STATE_GPRIME_ERROR_THRESHOLD:
            return False
        if self._is_continuous and metrics.prediction_error > 2.0:
            return False
        if len(getattr(self.gprime, "_replay_buffer", [])) < self.gprime.batch_size:
            return False
        return (self.cycle_count % STEADY_STATE_GPRIME_SKIP_MOD) != 0

    def _facts_ids(self) -> list:
        return [f.fact_id for f in self._relevant_facts]

    def _facts_summary(self) -> list:
        return [
            {
                "fact_id": f.fact_id,
                "confidence": round(float(f.confidence), 3),
            }
            for f in self._relevant_facts[:5]
        ]

    def _mechanism_for_reason(self, decision_reason: str) -> str:
        return {
            "rbta_safe": "rbta_safe",
            "rbta_limited": "rbta_limited",
            "geometry_frontier": "greedy_fallback",
            "asi_stale_safe": "asi_stale_safe",
            "explore": "explore",
            "continuous_explore": "explore",
            "d5_stay": "stay",
            "greedy_fallback": "greedy_fallback",
            # Default discrete path (D-156): geometry ablation must not land in "other"
            "ablation_pure_geometry": "greedy_fallback",
            "at_goal_explore": "explore",
            "prediction": "prediction",
            "continuous_mpc": "continuous",
        }.get(decision_reason, "other")

    def _chosen_label_from_rationale(self, rationale: dict) -> str:
        is_cont = bool(rationale.get("continuous"))
        if is_cont:
            ci = rationale.get("chosen_idx")
            if isinstance(ci, (int, float)) and int(ci) >= 0:
                return f"τ#{int(ci)}"
            return "τ"
        ci = rationale.get("chosen_idx")
        if isinstance(ci, (int, float)):
            idx = int(ci)
            names = (
                self.env.get_action_names()
                if hasattr(self.env, "get_action_names") else []
            )
            if 0 <= idx < len(names):
                return f"{names[idx]} #{idx}"
            return f"#{idx}"
        return "—"

    def _finalize_action_rationale(
        self,
        rationale: dict,
        *,
        decision_reason: str,
    ) -> dict:
        """Attach Phase 14 explain fields from cycle-computed selection state."""
        r = dict(rationale)
        r["decision_reason"] = decision_reason
        goal = self.current_goal
        gid = r.get("goal_id")
        if gid is None and goal is not None:
            gid = goal.drive_id
        if gid is not None:
            r["goal_id"] = int(gid)
            r["drive_id"] = int(gid)
        if "relevant_fact_ids" not in r:
            r["relevant_fact_ids"] = self._facts_ids()
        if "relevant_facts_summary" not in r:
            r["relevant_facts_summary"] = self._facts_summary()
        r["mechanism"] = self._mechanism_for_reason(decision_reason)
        r["chosen_label"] = self._chosen_label_from_rationale(r)
        return r

    def _neutral_action(self):
        """Safe-mode action: discrete stay index, or continuous zero vector.

        Continuous MuJoCo envs (Reacher/Pendulum) expose ``stay_action`` as an
        int for discrete-map compatibility; stepping with that int yields a
        0-d array and gymnasium raises ``Action dimension mismatch``.
        """
        getter = getattr(self.env, "neutral_action", None)
        if self._is_continuous:
            dim = int(
                getattr(self.action_space, "dim", self.env.action_space_size)
                or self.env.action_space_size
            )
            if callable(getter):
                action = np.asarray(getter(), dtype=np.float32)
                if action.shape == (dim,):
                    return action
                _log(
                    logger,
                    "warning",
                    "environment.neutral_action_shape_mismatch",
                    env_type=type(self.env).__name__,
                    expected=(dim,),
                    actual=action.shape,
                )
            return np.zeros(dim, dtype=np.float32)
        if callable(getter):
            return int(getter())
        _log(
            logger,
            "warning",
            "environment.neutral_action_fallback",
            env_type=type(self.env).__name__,
        )
        return int(getattr(self.env, "stay_action", 0))

    def _epistemic_entropy(self) -> float:
        """Epistemic uncertainty for D4 and A3.

        Reads from model's _last_mutual_info which each world model sets:
          - WorldModelMLP: MC-Dropout mutual information ≈ log(1+var)
        """
        mi = getattr(self.gprime, "_last_mutual_info", None)
        if mi is None:
            _log(logger, "debug", "cycle.epistemic_entropy.unavailable",
                 gprime_type=type(self.gprime).__name__)
            mi = 0.5
        return float(np.clip(float(mi), 0.0, 1.0))

    @staticmethod
    def _cycle_rng(seed: int) -> np.random.RandomState:
        """Per-decision RNG, seeded by cycle count so selection is reproducible.

        Single construction point so tests can patch it without replacing
        ``numpy.random.RandomState`` process-wide.
        """
        return np.random.RandomState(seed)

    def _decision_rng(self, stream: int, candidate: int = 0) -> np.random.RandomState:
        seed = np.random.SeedSequence(
            [self._run_seed, stream, self.cycle_count, candidate]
        ).generate_state(1)[0]
        return np.random.RandomState(seed)

    def _select_action(self):
        """Select action using goal-directed planning with MDIM goal awareness.

        Returns an int (discrete space) or an np.ndarray (continuous space,
        Phase 6 / A2). The continuous branch is MPC-style: sample K candidate
        actions, predict each via G', pick the one whose predicted next state
        best matches the goal reference. Prediction/goal-driven, NOT RL.

        Emergency fallback is checked first: if belief entropy is critically
        high, the agent defaults to instinctive stop behavior (STAY in
        GridWorld, zero torque in MuJoCo).
        """
        # Emergency fallback: instinctive stop under critical entropy
        if not self._is_continuous:
            entropy = float(
                np.mean(list(self.belief_entropies.values()))
                if self.belief_entropies else 0.5
            )
            event = self._fallback_controller.check(entropy, self.cycle_count)
            if event is not None:
                action = self._neutral_action()
                self.last_action_rationale = self._finalize_action_rationale({
                    "explored": False,
                    "eps": 0.0,
                    "goal_id": int(self.current_goal.drive_id) if self.current_goal else 1,
                    "continuous": False,
                    "best_score": None,
                    "k_candidates": 1,
                    "chosen_idx": int(action),
                    "task_lock": bool(self._task_lock),
                    "emergency_mode": True,
                    "emergency_entropy": float(entropy),
                    "selector_mode": "emergency_stop",
                    "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
                }, decision_reason="emergency")
                return action

        if self._is_continuous:
            return self._select_continuous_action()

        if self.current_state is None:
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": False, "eps": 0.0,
                "goal_id": int(self.current_goal.drive_id) if self.current_goal else 1,
                "continuous": False,
                "best_score": None, "k_candidates": 0,
                "chosen_idx": int(self.env.stay_action),
                "task_lock": bool(self._task_lock),
                "selector_mode": "no_state_fallback",
                "relevant_fact_ids": [],
            }, decision_reason="no_state")
            self.last_candidate_scores = []
            return self.env.stay_action

        if self.interventions.random_selector:
            rng = self._decision_rng(1)
            pick = int(rng.randint(0, self.env.action_space_size))
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": True, "eps": 1.0,
                "goal_id": int(self.current_goal.drive_id) if self.current_goal else 1,
                "continuous": False, "best_score": None,
                "k_candidates": int(self.env.action_space_size),
                "chosen_idx": pick, "task_lock": bool(self._task_lock),
                "selector_mode": "uniform_random",
                "tie_break": {"policy": "n/a", "tied_count": 0, "tied_actions": []},
                "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
            }, decision_reason="uniform_random")
            self.last_candidate_scores = []
            return pick

        goal = self.current_goal
        goal_id = goal.drive_id if goal else 1
        target = goal.target_state if goal else None

        geo_action: Optional[int] = None
        if hasattr(self.env, "agent_pos") and self.env.get_goal_position() is not None:
            geo_action, _, _ = self._select_greedy_grid_action()

        if (self.interventions.disable_blended_scorer and geo_action is None
                and hasattr(self.env, "grid") and hasattr(self.env, "agent_pos")):
            frontier = self._find_frontier_cell()
            scores = ([1.0 - self._compute_distance_gain(index)
                       for index in range(self.env.action_space_size)]
                      if frontier is not None else [])
            action = int(np.argmax(scores)) if scores else int(self._neutral_action())
            self.last_candidate_scores = scores
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": True,
                "eps": 0.0,
                "goal_id": int(goal_id),
                "continuous": False,
                "best_score": max(scores) if scores else None,
                "k_candidates": len(scores),
                "chosen_idx": action,
                "task_lock": bool(self._task_lock),
                "selector_mode": "geometry_frontier",
            }, decision_reason="geometry_frontier")
            return action

        if (
            self.interventions.frontier_fallback
            and not self.interventions.disable_blended_scorer
            and self._rbta_action_candidate_limit == 1
            and geo_action is None
            and hasattr(self.env, "grid")
            and hasattr(self.env, "agent_pos")
        ):
            frontier = self._find_frontier_cell()
            scores = (
                [1.0 - self._compute_distance_gain(index)
                 for index in range(self.env.action_space_size)]
                if frontier is not None else []
            )
            if scores:
                action = int(np.argmax(scores))
                self.last_candidate_scores = scores
                self.last_action_rationale = self._finalize_action_rationale({
                    "explored": True,
                    "eps": 0.0,
                    "goal_id": int(goal_id),
                    "continuous": False,
                    "best_score": max(scores),
                    "k_candidates": len(scores),
                    "chosen_idx": action,
                    "task_lock": bool(self._task_lock),
                    "selector_mode": "frontier_fallback",
                    "fallback": "geometry_frontier",
                }, decision_reason="rbta_frontier_fallback")
                return action

        if (self._rbta_action_candidate_limit == 1
                and (not self.interventions.disable_blended_scorer or geo_action is None)):
            action = int(geo_action) if geo_action is not None else int(self._neutral_action())
            self.last_candidate_scores = []
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": False,
                "eps": 0.0,
                "goal_id": int(goal_id),
                "continuous": False,
                "best_score": None,
                "k_candidates": 0,
                "chosen_idx": action,
                "task_lock": bool(self._task_lock),
                "selector_mode": "rbta_limited_fallback",
                "fallback": "geometry" if geo_action is not None else "neutral",
            }, decision_reason="rbta_limited")
            return action

        # Adaptive ε-greedy: explore less as model converges; task-lock reduces ε (P0-3)
        eps = max(0.02, 0.10 * (1.0 - self.cycle_count / 500.0))
        if self._task_lock:
            eps = 0.0
        rng = self._cycle_rng(self.cycle_count)
        if eps > 0.0 and rng.random() < eps:
            pick = int(rng.randint(0, self.env.action_space_size))
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": True, "eps": float(eps),
                "goal_id": int(goal_id), "continuous": False,
                "best_score": None,
                "k_candidates": int(self.env.action_space_size),
                "chosen_idx": pick,
                "task_lock": bool(self._task_lock),
                "selector_mode": "discrete_explore",
                "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
            }, decision_reason="explore")
            self.last_candidate_scores = []
            return pick

        # D5 (Energy Efficiency): prefer STAY for grid envs — skip under task-lock (P0-3)
        # Non-grid envs (bandit) have no meaningful stay action; fall through
        if (
            goal_id == 5
            and not self._task_lock
            and hasattr(self.env, 'grid')
        ):
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": False, "eps": float(eps),
                "goal_id": 5, "continuous": False,
                "best_score": None, "k_candidates": None,
                "note": "D5 energy: STAY",
                "chosen_idx": int(self.env.stay_action),
                "task_lock": bool(self._task_lock),
                "selector_mode": "energy_stay",
                "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
            }, decision_reason="d5_stay")
            self.last_candidate_scores = []
            return self.env.stay_action

        # Task-lock modulates goal context. Prediction-scored (blended) path runs
        # only when disable_blended_scorer=False; default returns geometry early.
        # Geometry suggestion (BFS/Manhattan) is blended as an uncertainty-weighted
        # prior — strongest when G' is uncertain, fading as confidence grows.
        # NEW-05 / D-156 / D-157: skip prediction-scored loop when geometry is forced
        should_skip_blended = self.interventions.disable_blended_scorer
        if should_skip_blended and geo_action is not None:
            # D-112/D-133 escape for plain GridWorld (no env.visited): when parked
            # on the extrinsic goal, periodically step to a legal neighbor so long
            # Observatory/static-goal runs do not STAY forever.
            probe = self._select_at_goal_neighbor_action()
            if probe is not None:
                scores = self._geometry_candidate_scores()
                self.last_action_rationale = self._finalize_action_rationale({
                    "explored": True, "eps": float(eps),
                    "goal_id": int(goal_id), "continuous": False,
                    "best_score": float(scores[probe]) if scores else None,
                    "k_candidates": int(self.env.action_space_size),
                    "chosen_idx": int(probe),
                    "task_lock": bool(self._task_lock),
                    "selector_mode": "pure_geometry_ablation",
                    "at_goal_explore": True,
                    "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
                }, decision_reason="at_goal_explore")
                self.last_candidate_scores = scores
                return int(probe)
            scores = self._geometry_candidate_scores()
            best = float(scores[int(geo_action)]) if scores else None
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": False, "eps": float(eps),
                "goal_id": int(goal_id), "continuous": False,
                "best_score": best,
                "k_candidates": int(self.env.action_space_size),
                "chosen_idx": int(geo_action),
                "task_lock": bool(self._task_lock),
                "selector_mode": "pure_geometry_ablation",
                "greedy_fallback": True,
                "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
            }, decision_reason="ablation_pure_geometry")
            self.last_candidate_scores = scores
            return geo_action

        best_action = self.env.stay_action
        best_score = -float("inf")
        action_confidences = []
        scores_per_action = [0.0] * self.env.action_space_size
        components_by_action: dict = {}
        scored_indices: list = []

        candidate_indices = range(self.env.action_space_size)
        if self._rbta_action_candidate_limit is not None:
            candidate_indices = list(candidate_indices)[
                : self._rbta_action_candidate_limit
            ]

        for action_idx in candidate_indices:
            action = np.zeros(self.env.action_space_size, dtype=np.float32)
            action[action_idx] = 1.0
            self.engine.update_action(action)

            try:
                predicted, confidence = self.engine.predict(
                    self.current_state, horizon=1,
                )
                # Null control for "did the prediction content help?": permute the
                # predicted vector with a seeded per-(cycle, action) RNG. The
                # historical implementation used the global numpy RNG and only
                # scrambled the pre-action prediction, never the candidate
                # scoring, so it was neither reproducible nor a valid control.
                if (self.interventions.prediction_mode == "scramble"
                        or self.interventions.candidate_prediction_mode == "scramble"):
                    perm = self._decision_rng(3, int(action_idx)).permutation(
                        len(predicted.values)
                    )
                    predicted = StateVector(
                        values=predicted.values[perm],
                        precision=predicted.precision,
                        timestamp=predicted.timestamp,
                        grounding_level=predicted.grounding_level,
                    )
                action_confidences.append(confidence)

                distance_gain = self._compute_distance_gain(action_idx)

                ramp = float(np.clip((self.cycle_count - 50) / 100.0, 0.0, 1.0))
                pga = self._predicted_goal_alignment(predicted)
                conf = min(confidence, 1.0)
                alignment = 0.0

                # P0-2: prediction-primary when model is uncertain (explore via G')
                mean_conf_preview = float(np.mean(action_confidences)) if action_confidences else conf
                prediction_primary = mean_conf_preview < 0.4

                if goal_id in (1, 3):
                    if target is not None:
                        alignment = self._state_space_alignment(predicted, target)
                    if prediction_primary:
                        base_score = 0.45 * pga + 0.35 * conf + 0.20 * (1.0 - distance_gain)
                        score = base_score + alignment * 0.15
                    else:
                        base_score = (1.0 - distance_gain) * 0.6 + conf * 0.2
                        base_score = base_score * (1.0 - ramp * 0.4) + pga * (ramp * 0.4)
                        score = base_score + alignment * 0.2 if target is not None else base_score
                elif goal_id in (2, 4):
                    if target is not None:
                        alignment = self._state_space_alignment(predicted, target)
                    if prediction_primary:
                        base_score = 0.35 * (1.0 - conf) + 0.25 * pga + 0.20 * (1.0 - distance_gain)
                        score = base_score + alignment * 0.2
                    else:
                        base_score = (1.0 - conf) * 0.5 + (1.0 - distance_gain) * 0.2
                        score = base_score + alignment * 0.3 if target is not None else base_score
                else:
                    state_align = self._state_space_alignment(predicted, target)
                    score = state_align
                    alignment = state_align

                # Geometry prior: boost action matching BFS/Manhattan when G' uncertain
                if geo_action is not None and action_idx == geo_action:
                    w_geo = max(0.0, 0.5 - conf)
                    score += w_geo * (1.0 - float(distance_gain))

                scores_per_action[action_idx] = float(score)
                scored_indices.append(int(action_idx))
                components_by_action[int(action_idx)] = {
                        "distance_gain": float(distance_gain),
                        "pga": float(pga),
                        "confidence": float(conf),
                        "alignment": float(alignment),
                        "prediction_primary": bool(prediction_primary),
                        "fact_boost": float(len(self._relevant_facts) > 0),
                    }
            except Exception as e:
                action_confidences.append(0.0)
                _log(logger, "warning", "action_selection.predict_failed",
                     error=str(e))
                continue

        # A flat score vector means the model expresses no preference between
        # candidates. Choosing by iteration order then silently means "MOVE_N",
        # which walked the agent into the north wall on most 10x10 cycles.
        # Resolve ties explicitly instead.
        if scored_indices:
            best_score = max(scores_per_action[i] for i in scored_indices)
            tied = [
                i for i in scored_indices
                if best_score - scores_per_action[i] <= TIE_TOLERANCE
            ]
            policy = self.interventions.tie_policy
            if len(tied) == 1:
                best_action = int(tied[0])
            elif policy == "defer" and geo_action is not None:
                best_action = int(geo_action)
            elif policy == "random":
                tie_rng = self._decision_rng(2)
                best_action = int(tied[int(tie_rng.randint(0, len(tied)))])
            else:
                best_action = int(tied[0])
            best_components = dict(components_by_action.get(best_action, {}))
            best_components["tie_break"] = {
                "policy": policy,
                "tied_count": len(tied),
                "tied_actions": tied,
            }
        else:
            best_action = int(self.env.stay_action)
            best_score = None
            best_components = {
                "tie_break": {
                    "policy": self.interventions.tie_policy,
                    "tied_count": 0,
                    "tied_actions": [],
                }
            }

        self.last_candidate_scores = scores_per_action

        selector_mode = "prediction_scored"
        decision_reason = "prediction"
        rationale = {
            "explored": False, "eps": float(eps),
            "goal_id": int(goal_id), "continuous": False,
            "best_score": max(0.0, float(best_score)) if best_score is not None else 0.0,
            "k_candidates": int(self.env.action_space_size),
            "chosen_idx": int(best_action),
            "task_lock": bool(self._task_lock),
            "selector_mode": selector_mode,
            "score_components": best_components,
            "prediction_backend": getattr(
                self.gprime, "discrete_inference_backend", None
            ),
            "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
        }
        self.last_action_rationale = self._finalize_action_rationale(
            rationale, decision_reason=decision_reason,
        )
        return best_action

    def _select_continuous_action(self) -> np.ndarray:
        """MPC-style continuous action selection (Phase 6 / A2).

        Sample K candidate actions ~ U(low, high); for each, predict the next
        state via G'; score by prediction confidence + goal-reference alignment
        + predicted-goal-alignment (PGA, neutral for non-grid envs). Return the
        argmax candidate as an np.ndarray within [low, high]. ε-greedy returns a
        random in-bounds action. Prediction/goal-driven — no reward, no value
        function, no policy gradient (A4/A5 preserved).

        A1 (Resource Boundedness): K·dim ≤ 16 forward passes per call.

        Emergency fallback check: if belief entropy is critically high, agent
        defaults to instinctive zero-torque (neutral) behavior.
        """
        entropy = float(
            np.mean(list(self.belief_entropies.values()))
            if self.belief_entropies else 0.5
        )
        event = self._fallback_controller.check(entropy, self.cycle_count)
        if event is not None:
            action = self._neutral_action()
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": False,
                "eps": 0.0,
                "goal_id": int(self.current_goal.drive_id) if self.current_goal else 1,
                "continuous": True,
                "best_score": None,
                "k_candidates": 1,
                "chosen_idx": None,
                "task_lock": bool(self._task_lock),
                "emergency_mode": True,
                "emergency_entropy": float(entropy),
                "selector_mode": "emergency_stop",
                "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
            }, decision_reason="emergency")
            return action

        space = self.action_space
        low, high = space.low, space.high
        K = 8
        if K * space.dim > 16:
            K = max(2, 16 // space.dim)

        rng = self._cycle_rng(self.cycle_count)
        eps = max(0.02, 0.10 * (1.0 - self.cycle_count / 500.0))
        goal = self.current_goal
        goal_id = goal.drive_id if goal else None
        if rng.random() < eps:
            self.last_action_rationale = self._finalize_action_rationale({
                "explored": True, "eps": float(eps),
                "goal_id": int(goal_id) if goal_id is not None else None,
                "continuous": True,
                "best_score": None, "k_candidates": int(K),
                "chosen_idx": None,
                "task_lock": bool(self._task_lock),
                "selector_mode": "continuous_explore",
                "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
            }, decision_reason="continuous_explore")
            self.last_candidate_scores = []
            return (low + (high - low) * rng.uniform(size=space.dim)).astype(np.float32)

        ref = getattr(self.env, "get_goal_reference", lambda: None)()
        ref = np.asarray(ref, dtype=np.float32) if ref is not None else None

        best_a, best_score, best_idx = None, -float("inf"), -1
        best_components: dict = {}
        cand_scores = []
        for _ in range(K):
            a = (low + (high - low) * rng.uniform(size=space.dim)).astype(np.float32)
            self.engine.update_action(a)
            try:
                predicted, confidence = self.engine.predict(self.current_state, horizon=1)
            except Exception:
                cand_scores.append(0.0)
                continue
            pga = self._predicted_goal_alignment(predicted)
            if ref is not None:
                min_d = min(predicted.values.shape[0], ref.shape[0])
                ref_align = float(np.clip(
                    1.0 - np.linalg.norm(predicted.values[:min_d] - ref[:min_d])
                    / max(np.linalg.norm(ref[:min_d]), 1e-6), 0.0, 1.0))
            else:
                ref_align = 0.5
            score = 0.4 * float(np.clip(confidence, 0.0, 1.0)) + 0.5 * ref_align + 0.1 * pga
            cand_scores.append(float(score))
            ci = len(cand_scores) - 1
            if score > best_score:
                best_score, best_a, best_idx = score, a, ci
                best_components = {
                    "confidence": float(np.clip(confidence, 0.0, 1.0)),
                    "ref_align": float(ref_align),
                    "pga": float(pga),
                }
        self.last_candidate_scores = cand_scores
        self.last_action_rationale = self._finalize_action_rationale({
            "explored": False, "eps": float(eps),
            "goal_id": int(goal_id) if goal_id is not None else None,
            "continuous": True,
            "best_score": float(best_score) if best_a is not None else None,
            "k_candidates": int(K),
            "chosen_idx": int(best_idx),
            "selector_mode": "continuous_mpc",
            "score_components": best_components,
            "relevant_fact_ids": [f.fact_id for f in self._relevant_facts],
        }, decision_reason="continuous_mpc")
        return best_a if best_a is not None else (
            low + (high - low) * 0.5).astype(np.float32)

    def _state_space_alignment(
        self,
        predicted: StateVector,
        target: Optional[StateVector],
    ) -> float:
        """Compute how well the predicted state matches the MDIM goal target.

        Uses weighted cosine similarity between predicted and target state
        vectors, where target precision weights each dimension's importance.

        When target is None or has no meaningful values, returns 0.5
        (neutral — no preference).

        Args:
            predicted: Predicted next state from G'.
            target: MDIM goal target_state (may be None).

        Returns:
            0.0-1.0 alignment score (1.0 = exact match).
        """
        if target is None:
            _log(logger, "debug", "cycle.state_alignment.no_target")
            return 0.5

        min_dim = min(
            predicted.values.shape[0],
            target.values.shape[0],
        )
        p = predicted.values[:min_dim].astype(np.float64)
        t = target.values[:min_dim].astype(np.float64)
        w = target.precision[:min_dim].astype(np.float64)

        p_norm = np.linalg.norm(p * w)
        t_norm = np.linalg.norm(t * w)
        if p_norm < 1e-8 or t_norm < 1e-8:
            _log(logger, "debug", "cycle.state_alignment.zero_norm",
                 p_norm=round(float(p_norm), 6),
                 t_norm=round(float(t_norm), 6))
            return 0.5

        cos_sim = float(np.dot(p * w, t * w) / (p_norm * t_norm))
        # Map [-1, 1] → [0, 1]
        return float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))

    def _predicted_goal_alignment(self, predicted: StateVector) -> float:
        """Score predicted state by proximity of predicted agent pos to goal.

        Extracts the predicted agent position from the first size² dims
        and measures Manhattan distance from the predicted peak to goal.
        Returns [0, 1] where 1.0 = peak predicted at goal position.
        Lower-bounded at 0.1 so it never fully blocks an action.
        """
        env = self.env
        goal_pos = env.get_goal_position()
        if goal_pos is None:
            _log(logger, "debug", "cycle.pred_goal_align.no_goal",
                 partial_obs=not hasattr(env, "agent_pos"))
            return 0.5
        if not hasattr(env, "agent_pos") or not hasattr(env, "size"):
            return 0.5
        n_pos = env.size * env.size
        pred_agent = predicted.values[:n_pos]
        peak = int(np.argmax(pred_agent))
        max_val = float(pred_agent[peak])
        if max_val < 0.05:
            _log(logger, "debug", "cycle.pred_goal_align.flat_prediction",
                 max_val=round(max_val, 4))
            return 0.5
        g_row, g_col = goal_pos
        p_row, p_col = peak // env.size, peak % env.size
        dist = abs(p_row - g_row) + abs(p_col - g_col)
        max_dist = 2 * (env.size - 1)
        return float(np.clip(1.0 - dist / max_dist, 0.1, 1.0))

    def _geometry_candidate_scores(self) -> list:
        """Per-action inverse-Manhattan scores for Observatory Action tab (geometry path)."""
        env = self.env
        if not (hasattr(env, "agent_pos") and hasattr(env, "grid")):
            return []
        goal_pos = env.get_goal_position()
        if goal_pos is None:
            return []
        names = env.get_action_names() if hasattr(env, "get_action_names") else []
        deltas_fn = getattr(env, "get_action_deltas", None)
        deltas = deltas_fn() if callable(deltas_fn) else {}
        grid = getattr(env, "observed_grid", env.grid)
        agent_pos = env.agent_pos
        scores: list = []
        for action_idx, name in enumerate(names):
            dr, dc = deltas.get(name, (0, 0))
            row = agent_pos[0] + dr
            col = agent_pos[1] + dc
            if not (0 <= row < env.size and 0 <= col < env.size):
                scores.append(0.0)
                continue
            if grid[row, col] == env.WALL:
                scores.append(0.0)
                continue
            dist = abs(row - goal_pos[0]) + abs(col - goal_pos[1])
            scores.append(1.0 / max(dist, 1))
        return scores

    def _select_at_goal_neighbor_action(self) -> Optional[int]:
        """Legal non-STAY step when parked on extrinsic goal (no env.visited required).

        Fires every 50 cycles or during post-goal-switch cooldown, restoring the
        intent of D-112/D-133 for plain GridWorld used by Observatory.
        """
        env = self.env
        if not (hasattr(env, "agent_pos") and hasattr(env, "grid")):
            return None
        goal_pos = env.get_goal_position()
        if goal_pos is None:
            return None
        agent_pos = env.agent_pos
        if tuple(agent_pos) != tuple(goal_pos):
            return None
        should_probe = (
            self.cycle_count > 0
            and (self.cycle_count % 50 == 0 or self._goal_switch_cooldown > 0)
        )
        if not should_probe:
            return None
        names = env.get_action_names() if hasattr(env, "get_action_names") else []
        deltas_fn = getattr(env, "get_action_deltas", None)
        deltas = deltas_fn() if callable(deltas_fn) else {}
        grid = getattr(env, "observed_grid", env.grid)
        candidates: list = []
        for action_idx, name in enumerate(names):
            if name == "STAY":
                continue
            dr, dc = deltas.get(name, (0, 0))
            row = agent_pos[0] + dr
            col = agent_pos[1] + dc
            if not (0 <= row < env.size and 0 <= col < env.size):
                continue
            if grid[row, col] == env.WALL:
                continue
            candidates.append(int(action_idx))
        if not candidates:
            return None
        rng = self._cycle_rng(int(self.cycle_count) + 17)
        return int(candidates[int(rng.randint(0, len(candidates)))])

    def _select_greedy_grid_action(
        self,
        *,
        explore_ties: bool = False,
        at_goal_explore: bool = False,
    ) -> tuple:
        """One-step Manhattan controller using observed goal/walls (fair vs greedy_observed).

        On large plain GridWorld benchmarks (size >= 10), one-step greedy traps in maze
        local minima behind barrier walls; use BFS for the first path step instead.
        ScenarioGridWorld wrappers (causal eval partial-map) keep one-step greedy.
        """
        env = self.env
        goal_pos = env.get_goal_position()
        if goal_pos is None:
            return env.stay_action, 0.0, {}
        agent_pos = env.agent_pos
        grid_size = getattr(env, "size", 0)
        use_bfs_planner = (
            grid_size >= 10
            and not hasattr(env, "base")
            and hasattr(env, "grid")
            and not at_goal_explore
        )
        if use_bfs_planner and tuple(agent_pos) != tuple(goal_pos):
            from phca.evaluation.baselines.search import bfs_action

            best_action = bfs_action(env, full_info=False)
            best_distance = abs(agent_pos[0] - goal_pos[0]) + abs(agent_pos[1] - goal_pos[1])
            score = 1.0 / max(best_distance, 1)
            return best_action, score, {
                "distance_gain": 0.0,
                "pga": 0.0,
                "confidence": 1.0,
                "alignment": 0.0,
                "prediction_primary": False,
                "fact_boost": float(len(self._relevant_facts) > 0),
                "greedy_fallback": True,
                "bfs_planner": True,
            }
        grid = getattr(env, "observed_grid", env.grid)
        best_action = env.stay_action
        best_distance = abs(agent_pos[0] - goal_pos[0]) + abs(agent_pos[1] - goal_pos[1])
        best_unvisited = False
        action_names = env.get_action_names()
        deltas_fn = getattr(env, "get_action_deltas", None)
        deltas = deltas_fn() if callable(deltas_fn) else {}
        visited = getattr(env, "visited", None)

        def _dest_unvisited(action_idx: int) -> bool:
            if visited is None:
                return False
            dr, dc = deltas[action_names[action_idx]]
            return (agent_pos[0] + dr, agent_pos[1] + dc) not in visited

        for action_idx, name in enumerate(action_names):
            dr, dc = deltas[name]
            row = agent_pos[0] + dr
            col = agent_pos[1] + dc
            if not (0 <= row < env.size and 0 <= col < env.size):
                continue
            if grid[row, col] == env.WALL:
                continue
            dist = abs(row - goal_pos[0]) + abs(col - goal_pos[1])
            cand_unvisited = visited is not None and (row, col) not in visited
            if dist < best_distance:
                best_distance = dist
                best_action = action_idx
                best_unvisited = cand_unvisited
            elif (
                explore_ties
                and dist == best_distance
                and cand_unvisited
                and not best_unvisited
            ):
                best_action = action_idx
                best_unvisited = True

        if (
            at_goal_explore
            and tuple(agent_pos) == tuple(goal_pos)
            and visited is not None
        ):
            for action_idx, name in enumerate(action_names):
                if name == "STAY":
                    continue
                dr, dc = deltas[name]
                row = agent_pos[0] + dr
                col = agent_pos[1] + dc
                if not (0 <= row < env.size and 0 <= col < env.size):
                    continue
                if grid[row, col] == env.WALL:
                    continue
                if (row, col) not in visited:
                    best_action = action_idx
                    best_distance = abs(row - goal_pos[0]) + abs(col - goal_pos[1])
                    break

        score = 1.0 / max(best_distance, 1)
        return best_action, score, {
            "distance_gain": 0.0,
            "pga": 0.0,
            "confidence": 1.0,
            "alignment": 0.0,
            "prediction_primary": False,
            "fact_boost": float(len(self._relevant_facts) > 0),
            "greedy_fallback": True,
        }

    def _find_frontier_cell(self) -> tuple[int, int] | None:
        """Find nearest unobserved cell as exploration target when goal unknown.

        Skips known walls so the agent doesn't try walking through them toward
        an unreachable frontier cell (P2.3 fix).  The agent can still discover
        unknown walls by probing them — only known (already-discovered) walls
        are excluded as targets.
        """
        env = self.env
        observed = getattr(env, "_observed_cells", None)
        if observed is None:
            base = getattr(env, "base", None)
            observed = getattr(base, "_observed_cells", None) if base is not None else None
        if observed is None or not hasattr(env, "agent_pos"):
            return None
        known_walls = getattr(env, "_known_walls", None)
        if known_walls is None:
            base = getattr(env, "base", None)
            known_walls = getattr(base, "_known_walls", None) if base is not None else None
        ar, ac = env.agent_pos
        best, best_dist = None, float("inf")
        for r in range(env.size):
            for c in range(env.size):
                if not observed[r, c]:
                    if known_walls is not None and known_walls[r, c]:
                        continue
                    d = abs(ar - r) + abs(ac - c)
                    if d < best_dist:
                        best_dist = d
                        best = (r, c)
        return best

    def _compute_distance_gain(self, action_idx: int) -> float:
        """Compute normalized distance gain for an action.

        Returns 0.0 if action moves directly toward goal, 1.0 if away,
        0.5 if same distance or environment lacks position information.
        Continuous metric: (current_dist - new_dist) / current_dist mapped
        to [0, 1] where lower = better.

        When goal is unknown (partial obs, not yet seen), uses nearest
        unobserved cell as proxy goal (frontier exploration).

        STAY (idx=4) penalized when not at goal (0.7 vs 0.5) to discourage
        lingering. For environments without position, falls back to 0.5 (neutral).
        """
        env = self.env
        goal_pos = env.get_goal_position()
        if goal_pos is not None and hasattr(env, "agent_pos"):
            if hasattr(env, "grid") and hasattr(env, "WALL"):
                grid = getattr(env, "observed_grid", env.grid)
                deltas_fn = getattr(env, "get_action_deltas", None)
                if not callable(deltas_fn):
                    return 0.5
                action_names = env.get_action_names()
                dr, dc = deltas_fn()[action_names[action_idx]]
                new_row = env.agent_pos[0] + dr
                new_col = env.agent_pos[1] + dc

                if not (0 <= new_row < env.size and 0 <= new_col < env.size):
                    return 1.0
                if grid[new_row, new_col] == env.WALL:
                    return 1.0

                g_row, g_col = goal_pos
                current_dist = abs(env.agent_pos[0] - g_row) + abs(env.agent_pos[1] - g_col)
                new_dist = abs(new_row - g_row) + abs(new_col - g_col)

                if current_dist == 0:
                    # At goal: STAY (gain=1.0 → 0.0 best), leaving goal (gain=-1.0 → 1.0 worst)
                    gain = 1.0 if new_dist == current_dist else -1.0
                    return float(np.clip((1.0 - gain) / 2.0, 0.0, 1.0))

                if action_idx == self.env.stay_action and new_dist == current_dist:
                    return 0.7

                gain = (current_dist - new_dist) / current_dist
                return float(np.clip((1.0 - gain) / 2.0, 0.0, 1.0))
        # Frontier exploration: when goal unknown, move toward nearest unobserved cell
        frontier = self._find_frontier_cell()
        if frontier is not None and hasattr(env, "agent_pos"):
            if hasattr(env, "grid") and hasattr(env, "WALL"):
                grid = getattr(env, "observed_grid", env.grid)
                deltas_fn = getattr(env, "get_action_deltas", None)
                if callable(deltas_fn):
                    action_names = env.get_action_names()
                    if action_idx < len(action_names):
                        dr, dc = deltas_fn()[action_names[action_idx]]
                        new_row = env.agent_pos[0] + dr
                        new_col = env.agent_pos[1] + dc
                        if 0 <= new_row < env.size and 0 <= new_col < env.size and grid[new_row, new_col] != env.WALL:
                            g_row, g_col = frontier
                            current_dist = abs(env.agent_pos[0] - g_row) + abs(env.agent_pos[1] - g_col)
                            new_dist = abs(new_row - g_row) + abs(new_col - g_col)
                            if current_dist == 0:
                                gain = 1.0 if new_dist == current_dist else -1.0
                                return float(np.clip((1.0 - gain) / 2.0, 0.0, 1.0))
                            if action_idx == self.env.stay_action and new_dist == current_dist:
                                return 0.7
                            gain = (current_dist - new_dist) / current_dist
                            return float(np.clip((1.0 - gain) / 2.0, 0.0, 1.0))
        _log(logger, "debug", "cycle.distance_gain.fallback",
             goal_known=goal_pos is not None,
             frontier=frontier is not None,
             has_agent=hasattr(env, "agent_pos"),
             has_grid=hasattr(env, "grid"))
        return 0.5

    def _compute_cycle_flops(self) -> float:
        """Compute total FLOPs for current cycle (C3 fix: unified energy signal).

        Returns FLOP count for the dominant compute module (G').
        Used by both D5 (mdim_context) and RBTA (energy_log) so both
        derive energy from the same underlying computation.
        """
        if hasattr(self.gprime, 'hidden_dim'):
            h = self.gprime.hidden_dim
            s = self.state_dim
            a = self.gprime.action_dim
            fwd = 2.0 * ((s + a) * h + h * h + h * s)
            bs = getattr(self.gprime, 'batch_size', 64)
            ts = getattr(self.gprime, 'train_steps', 8)
            passes = bs * ts
            return fwd * passes * 3.0
        if hasattr(self.gprime, 'state_dim'):
            s = getattr(self.gprime, 'state_dim', self.state_dim)
            return 2.0 * s ** 3 + 4.0 * s ** 2
        _log(logger, "debug", "cycle.flops_estimate_unavailable",
             gprime_type=type(self.gprime).__name__)
        return 0.0

    def _estimate_empowerment(self) -> float:
        """Estimate empowerment I(S';A|S) from the world model (C2 fix).

        Uses model-specific methods:
          - MLP G' (WorldModelMLP): MC Dropout-based Gaussian MI via
            estimate_empowerment() (C2 fix — replaces std(confidences)).

        Falls back to 0.3 if no model-specific method is available.

        Returns:
            Float in [0.0, 1.0] estimating empowerment.
        """
        if self.current_state is None:
            _log(logger, "debug", "cycle.empowerment.no_state")
            return 0.3

        if hasattr(self.gprime, 'estimate_empowerment'):
            empowerment = self.gprime.estimate_empowerment(self.current_state)
            return float(np.clip(empowerment, 0.0, 1.0))

        _log(logger, "debug", "cycle.empowerment.fallback",
             gprime_type=type(self.gprime).__name__)
        return 0.3

    def _compute_phi_criticality(self) -> float:
        """Return the current cached Φ (gradient-norm criticality).

        Φ is updated in ``_update_phi_from_gradient()`` which runs after
        each G' backward pass.  Between backward passes the cached value
        persists unchanged.
        """
        return self._cached_phi

    def _update_phi_from_gradient(self) -> None:
        """Read the fresh input gradient from G' backward pass and update cached Φ.

        Φ = (2/π) * arctan(||dL/dx_state|| / sqrt(state_dim)), EMA-filtered.
        The arctan maps [0, ∞) → [0, 1) so PID setpoints and MDIM drive
        targets need no adjustment from the old error-volatility heuristic.
        """
        if not isinstance(self.gprime, WorldModelMLP):
            _log(logger, "debug", "cycle.phi_update.skipped_non_mlp",
                 gprime_type=type(self.gprime).__name__)
            return
        try:
            raw = self.gprime.last_input_sensitivity(self.state_dim)
        except Exception:
            return
        normalized = float(np.arctan(raw) * 2.0 / np.pi)
        self._cached_phi = self._cached_phi * 0.7 + normalized * 0.3

    def _scaled_hpm_composite_bounds(
        self, hpm_bounds: Optional[Dict[str, float]],
    ) -> tuple[float, float]:
        """Scale HPM composite bounds for large GridWorld state dimensions."""
        if hpm_bounds is None:
            _log(logger, "debug", "cycle.hpm_bounds_fallback",
                 state_dim=self.state_dim)
        reg_b_time = hpm_bounds["B_time"] if hpm_bounds else 0.200
        reg_b_energy = hpm_bounds.get("B_energy", 10.0) if hpm_bounds else 10.0
        if grid_scale(self.state_dim) > 1.0:
            reg_b_time = scaled_time_bound(self.state_dim, reg_b_time)
            reg_b_energy = reg_b_energy * grid_scale(self.state_dim)
        return reg_b_time, reg_b_energy

    def _build_full_composition_tree(
        self, reg_b_time: float, reg_b_energy: float,
    ) -> dict:
        """Build the standard full-cycle composition tree for RBTA.

        Built once per cycle by ``step()``.
        """
        return {
            "type": "SEQUENCE", "id": "cognitive_cycle",
            "children": [
                "ASI", "WM", "PE",
                {"type": "PARALLEL", "id": "regulation_block",
                 "children": ["MDIM", "CR", "HPM"],
                 "bounds": {"B_time": reg_b_time, "B_energy": reg_b_energy}},
                "ACTION", "PEU", "CYCLE",
            ],
            "bounds": {
                "B_time": reg_b_time * 2 + 0.050,
                "B_energy": reg_b_energy * 2 + 0.010,
            },
        }

    def _build_hpm_spec(self) -> dict:
        """Build the standard full-cycle HPM specification for RBTA bound computation.

        Built once per cycle by ``_run_perception_cycle``.
        """
        return {
            "type": "SEQUENCE", "id": "cognitive_cycle",
            "children": [
                {"type": "ASI_Input", "id": "ASI", "dim": self.state_dim},
                {"type": "SEQUENCE", "id": "prediction_block",
                 "children": ["WM", {"type": "Predict", "id": "G'_PE", "horizon": 1}]},
                {"type": "PARALLEL", "id": "regulation_block",
                 "children": ["MDIM", "CR", "HPM"]},
                "ACTION",
                {"type": "SEQUENCE", "id": "feedback_block",
                 "children": ["PEU"]},
                "CYCLE",
            ],
        }

    def _rbta_preflight_check(
        self,
        metrics: CycleMetrics,
        hpm_spec: Dict[str, Any],
    ) -> EnforcerAction:
        """Partial RBTA check after regulation, before action selection.

        Uses measured module timings collected so far. Same-cycle TERMINATE
        skips feedback (STAY); INTERRUPT limits prediction rollouts.
        """
        self._collect_runtime_log(metrics)
        hpm_bounds = self.hpm_validator.compute_bounds(hpm_spec, self.runtime_log)
        reg_b_time, reg_b_energy = self._scaled_hpm_composite_bounds(hpm_bounds)
        composition_tree = {
            "type": "SEQUENCE",
            "id": "cognitive_cycle",
            "children": [
                "ASI",
                "WM",
                "PE",
                {
                    "type": "PARALLEL",
                    "id": "regulation_block",
                    "children": ["MDIM", "CR", "HPM"],
                    "bounds": {"B_time": reg_b_time, "B_energy": reg_b_energy},
                },
            ],
            "bounds": {
                "B_time": reg_b_time + 0.050,
                "B_energy": reg_b_energy + 0.010,
            },
        }
        _, action = self.rbta.check_cycle(
            runtime_log=self.runtime_log,
            memory_log=self.memory_log,
            energy_log=self.energy_log,
            belief_entropies=self.belief_entropies,
            sensor_failure_count=self.sensor_failure_count,
            asi_failure_limit=self.asi_failure_limit,
            composition_tree=composition_tree,
            warmup=(self.cycle_count == 0),
        )
        return action

    def _collect_runtime_log(self, metrics: Optional[CycleMetrics] = None) -> None:
        """Collect module runtime/memory/energy logs for RBTA from actual measurements.

        Uses time.perf_counter() timings from metrics.module_timings.
        Memory/energy/entropy are still estimated (need instrumentation in Phase 3.3+):
          - Energy: runtime * 50.0 clamped [0.1, 10.0] for non-G' modules.
            G' uses FLOP-based estimate via ``_cycle_flops / ENERGY_NORM_FLOPS``.
          - Memory: formulaic estimates from state dimensionality (``state_dim * 4 * N``).
          - Modules without a meaningful entropy signal omit that measurement.
            G' uses MC-Dropout mutual information; active MDIM uses drive-deficit entropy.

        Args:
            metrics: Current cycle's metrics (with module_timings populated).
                If None (e.g., during testing), uses hardcoded fallback.
        """
        if not self._warned_estimated_bounds:
            self._warned_estimated_bounds = True
            _log(logger, "warning", "rbta.estimated_bounds",
                 detail="energy=runtime×50 memory=formulaic entropy=G'_and_active_MDIM_only")
        # Map metric keys → RBTA module IDs
        # Map metric keys → RBTA module IDs.
        # NOTE: action_selection uses "ACTION" (not "WM") to avoid overwriting
        # the WM memory_write timing in runtime_log. Previously both mapped to
        # "WM", causing WM's runtime_log entry to show action_selection time
        # (~10ms) instead of memory_write time (~0.02ms), which exceeded WM's
        # B_time=0.005 bound every cycle (P2-G fix: timing_map collision).
        timing_map = {
            "sanitize": "ASI",
            "memory_write": "WM",
            "prediction": "PE",
            "peu": "PEU",
            "action_selection": "ACTION",
            "env_step": "ENV",
            "gprime_learn": "G'",
            "mdim": "MDIM",
            "cr": "CR",
            "hpm": "HPM",
            "rbta": "CYCLE",
        }
        if metrics is not None:
            self.runtime_log = {
                module_id: (metrics.module_timings.get(metric, 0.0) / 1000.0)
                for metric, module_id in timing_map.items()
            }
        else:
            # Fallback for tests that call _collect_runtime_log() without metrics
            self.runtime_log = {
                module_id: 0.001 for module_id in set(timing_map.values())
            }
            self.runtime_log["G'"] = 0.001  # G' not in timing_map but expected by tests
        # Memory estimates from state dimensionality
        sd = self.state_dim
        if isinstance(self.gprime, WorldModelMLP):
            g_mem = estimate_mlp_memory_bytes(
                sd, self.gprime.action_dim, self.gprime.hidden_dim, self.gprime.replay_capacity,
            )
        else:
            g_mem = max(10_000, sd * sd * 4 * 5)
        self.memory_log = {
            "ASI": max(1_000, sd * 4 * 2),
            "WM": max(1_000, sd * 4 * 7),
            "G'": g_mem,
            "PE": max(1_000, sd * 4 * 3),
            "PEU": max(500, sd * 4),
            "MDIM": 20_000, "CR": 10_000,
            "HPM": 10_000,
        }
        # Energy estimates — FLOP-based primary signal for G' (AF-005 fix).
        # MLP FLOPs/cycle: replay-buffer only (G-017), ~30M FLOPs at h=128, bs=32, ts=4.
        # Gaussian FLOPs/cycle: O(s^3) for covariance + O(s^2) for posterior → ~600K FLOPs.
        # For other modules, runtime*50.0 fallback provides ordinal plausibility.
        self.energy_log = {}
        for mod, runtime_s in self.runtime_log.items():
            self.energy_log[mod] = max(0.1, min(10.0, runtime_s * 50.0))
        # Fill any missing standard modules at realistic baseline
        baseline = {"ASI": 2.0, "WM": 1.0, "G'": 5.0}
        for mod, val in baseline.items():
            if mod not in self.energy_log:
                self.energy_log[mod] = val
        # FLOP-based G' energy (C3 fix: unified with MDIM energy_cost via self._cycle_flops)
        if self._cycle_flops > 0:
            gprime_energy = self._cycle_flops / ENERGY_NORM_FLOPS
            self.energy_log["G'"] = max(0.1, min(10.0, gprime_energy))
        # Belief entropy from MC-dropout epistemic uncertainty (A3: Incomplete Knowledge)
        # Collect entropy for all modules with entropy_floor bounds so RBTA
        # can enforce the invariant globally, not just on G'.
        g_entropy = self._epistemic_entropy()
        self.belief_entropies = {"G'": g_entropy}
        # MDIM drive-deficit entropy: how spread out drive selection is
        if self.interventions.enable_mdim and self.mdim is not None:
            deficits = np.array([self.mdim.drives[d].deficit for d in range(1, 7)], dtype=np.float64)
            d_norm = deficits / (deficits.sum() + 1e-8)
            d_ent = float(-np.sum(d_norm * np.log(d_norm + 1e-8))) / np.log(6.0)
            self.belief_entropies["MDIM"] = d_ent
        self._entropy_na_modules = (
            "ASI", "WM", "PE", "PEU", "CR", "HPM", "ACTION",
        )
        if not getattr(self, "_entropy_scope_logged", False):
            self._entropy_scope_logged = True
            _log(
                logger, "info", "rbta.entropy_scope",
                real_modules=list(self.belief_entropies),
                entropy_na_modules=list(self._entropy_na_modules),
                detail="A3 floors enforced only where epistemic entropy is measured",
            )

    # ── G' Factory Helpers ────────────────────────────────────

    def _refresh_gprime_coverage(self) -> None:
        """Record the supported model's state coverage and learning hooks."""
        self.gprime_modeled_dims = int(self.state_dim)
        self.gprime_coverage_ratio = 1.0

    @classmethod
    def _build_gprime(
        cls,
        state_dim: int,
        action_dim: int,
        use_mlp: bool = False,
        use_continuous: bool = False,
        mlp_hidden_dim: int = 128,
        mlp_lr: float = 0.2,
        seed: int = 42,
        position_dim: Optional[int] = None,
    ) -> Any:
        """Build the supported NumPy world model."""
        if not use_mlp:
            raise ValueError("graph world model was removed; use the default MLP")
        return WorldModelMLP(
            state_dim=state_dim, action_dim=action_dim,
            hidden_dim=mlp_hidden_dim, seed=seed, lr=mlp_lr,
            position_dim=position_dim,
        )

    # ── Unified Builder (Phase 4) ─────────────────────────────

    @classmethod
    def build(
        cls,
        env: EnvironmentProtocol,
        seed: int = 42,
        use_mlp: bool = True,
        use_continuous: bool = False,
        mlp_lr: float = 0.2,
        mlp_hidden_dim: int = 128,
        gprime_b_time: float = 0.020,
        action_b_time: float = 0.030,
        action_b_energy: float = 10.0,
        observers: Optional[Sequence[CycleObserver]] = None,
        interventions: Optional[InterventionConfig] = None,
        trace_collector: Optional[TraceCollector] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> CognitiveCycle:
        """Build a fully-configured cognitive cycle for any EnvironmentProtocol.

        This is the canonical builder — accepts any environment implementing
        EnvironmentProtocol and wires up all PHCA modules with appropriate
        dimensions based on env.get_state_dim() and env.action_space_size.

        Args:
            env: An environment implementing EnvironmentProtocol
                (e.g., GridWorld, MuJoCoSimpleEnv).
            seed: Random seed for reproducibility.
            use_mlp: Must be True; the graph world model is archived.
            use_continuous: Retained for compatibility; the MLP supports both spaces.
            mlp_lr: Learning rate for MLP (default 0.1; use 0.05 for
                smooth continuous targets like MuJoCo).
            mlp_hidden_dim: MLP hidden layer size (default 128).
            gprime_b_time: RBTA time bound for G' module in seconds
                (default 0.020; use 0.080 for MuJoCo with physics sim overhead).
            action_b_time: RBTA time bound for ACTION module in seconds
            action_b_energy: RBTA energy bound for ACTION module.
            observers: Objects whose ``on_cycle(cycle, metrics)`` runs after each cycle.

        Returns:
            Configured CognitiveCycle instance.
        """
        validate_environment(env)
        state_dim = env.get_state_dim()
        action_dim = env.action_space_size
        if not use_mlp:
            raise ValueError("graph world model was removed; use the default MLP")
        if mlp_hidden_dim <= 0:
            raise ValueError("mlp_hidden_dim must be positive")
        if mlp_lr <= 0:
            raise ValueError("mlp_lr must be positive")
        if gprime_b_time <= 0 or action_b_time <= 0 or action_b_energy <= 0:
            raise ValueError("RBTA time and energy bounds must be positive")
        position_dim = int(env.size * env.size) if hasattr(env, "size") else None

        sanitizer = ASISanitizer(
            sensor_dim=state_dim, v_max=100.0, epsilon_confidence=0.01,
        )
        m1 = M1SensoryBuffer(sensor_dim=state_dim)
        m2 = M2WorkingMemory(capacity=7)

        gprime = cls._build_gprime(
            state_dim=state_dim,
            action_dim=action_dim,
            use_mlp=use_mlp,
            use_continuous=use_continuous,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_lr=mlp_lr,
            seed=seed,
            position_dim=position_dim,
        )

        engine = PredictionEngine(gprime)
        peu = PredictionErrorUnit()
        iv = interventions or InterventionConfig()
        rbta = RBTAEnforcer(module_bounds=DEFAULT_MODULE_BOUNDS)

        rbta.update_bounds(
            "ACTION",
            ResourceBounds(B_time=action_b_time, B_mem=10_000, B_energy=action_b_energy),
        )
        for module_id, bounds in grid_rbta_bounds(
            state_dim=state_dim,
            gprime=gprime,
            b_time=gprime_b_time,
            action_b_time=action_b_time,
        ).items():
            rbta.update_bounds(module_id, bounds)

        mdim = MDIM(state_dim=state_dim)
        adaptive_controller = AdaptiveParameterController()
        hpm_validator = HPMValidator()
        cycle = cls(
            sanitizer=sanitizer, m1=m1, m2=m2, gprime=gprime,
            engine=engine, peu=peu, rbta=rbta,
            mdim=mdim,
            adaptive_controller=adaptive_controller,
            hpm_validator=hpm_validator, env=env,
            state_dim=state_dim,
            observers=observers,
            interventions=iv,
            trace_collector=trace_collector,
            seed=seed,
            clock=clock,
        )
        cycle._refresh_gprime_coverage()
        return cycle

    # ── Backward-Compatible Builders ───────────────────────

    @classmethod
    def build_for_mujoco(
        cls,
        env_name: str = "InvertedPendulum-v5",
        seed: int = 42,
        use_mlp: bool = True,
        use_continuous: bool = True,
        render_mode: Optional[str] = None,
        observers: Optional[Sequence[CycleObserver]] = None,
        interventions: Optional[InterventionConfig] = None,
        trace_collector: Optional[TraceCollector] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> CognitiveCycle:
        """Build a cognitive cycle for a MuJoCo physics environment.

        Thin wrapper around build() that creates a MuJoCoSimpleEnv.
        Uses MuJoCo-appropriate defaults: MLP with LR=0.05, higher RBTA
        bounds for G' (0.120s), ACTION (0.080s, MPC only), and ENV (0.250s,
        physics step) on variable CI runners (D-128, D-131).

        Args:
            env_name: gymnasium MuJoCo environment ID.
            seed: Random seed.
            use_mlp: Must be True; the graph world model is archived.
            use_continuous: Retained for compatibility.
            render_mode: Gymnasium render mode (None for headless, "human" for a window).
            observers: Objects whose ``on_cycle(cycle, metrics)`` runs after each cycle.

        Returns:
            Configured CognitiveCycle instance.

        Raises:
            ImportError: If gymnasium is not installed.
        """
        from phca.environments.mujoco_env import MuJoCoSimpleEnv

        env = MuJoCoSimpleEnv(env_name=env_name, seed=seed, render_mode=render_mode)

        cycle = cls.build(
            env=env, seed=seed,
            use_mlp=use_mlp, use_continuous=use_continuous,
            mlp_lr=0.05,              # lower LR for smooth continuous targets
            gprime_b_time=0.120,      # MuJoCo + MLP learn headroom (D-128)
            action_b_time=0.080,      # MPC only (D-131; env.step → ENV)
            action_b_energy=4.0,      # Runtime-derived ACTION energy (time×50)
            observers=observers,
            interventions=interventions,
            trace_collector=trace_collector,
            clock=clock,
        )
        cycle.rbta.update_bounds(
            "ENV",
            ResourceBounds(B_time=0.250, B_mem=10_000, B_energy=12.5),
        )
        # MuJoCo live/replay runs add small but repeatable regulator overhead on
        # shared runners, especially around Reacher camera/continuous-control
        # sessions. Widen only the lightweight regulator modules here rather than
        # masking the main ACTION/ENV/G' bounds globally.
        cycle.rbta.update_bounds(
            "CR",
            ResourceBounds(B_time=0.010, B_mem=50_000, B_energy=5.0),
        )
        cycle.rbta.update_bounds(
            "HPM",
            ResourceBounds(B_time=0.008, B_mem=50_000, B_energy=5.0),
        )
        # MLP MC-Dropout mutual info on MuJoCo can dip below the default 0.01
        # entropy_floor (calibrated for GridWorld discrete G'); relax to 0.001.
        gprime_bounds = cycle.rbta._bounds.get("G'")
        if gprime_bounds is not None:
            cycle.rbta.update_bounds(
                "G'",
                ResourceBounds(
                    B_time=gprime_bounds.B_time,
                    B_mem=gprime_bounds.B_mem,
                    B_energy=gprime_bounds.B_energy,
                    entropy_floor=0.001,
                ),
            )
        return cycle

    @classmethod
    def build_for_env(
        cls,
        size: int = 5,
        seed: int = 42,
        state_dim: Optional[int] = None,
        use_continuous: bool = False,
        use_mlp: bool = True,
        obstacles: Optional[List[tuple]] = None,
        action_slip: float = 0.0,
        maze: bool = False,
        partial_obs_radius: Optional[int] = None,
        observers: Optional[Sequence[CycleObserver]] = None,
        interventions: Optional[InterventionConfig] = None,
        trace_collector: Optional[TraceCollector] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> CognitiveCycle:
        """Build a cognitive cycle for GridWorld.

        Thin wrapper around build() that creates a GridWorld environment.
        Uses the NumPy MLP world model and GridWorld-appropriate RBTA bounds.

        Args:
            size: GridWorld size (5, 10, or 20).
            seed: Random seed.
            state_dim: Override state dimensionality (default: auto from env).
            use_continuous: Retained for compatibility; the MLP supports both spaces.
            use_mlp: Must be True; the graph world model is archived.
            obstacles: Wall positions. With ``maze=True``, ``None`` preserves
                GridWorld's maze generation; ``[]`` explicitly requests an
                empty obstacle set. The non-maze builder keeps its historical
                open-grid default when this is omitted.
            partial_obs_radius: If set, walls are remembered within a square
                radius and the goal becomes known within Manhattan distance;
                the local 3x3 view remains visible. None means full observability.
            observers: Objects whose ``on_cycle(cycle, metrics)`` runs after each cycle.

        Returns:
            Configured CognitiveCycle instance.
        """
        env = GridWorld(
            size=size,
            obstacles=(
                obstacles if obstacles is not None or maze else []
            ),
            seed=seed,
            action_slip=action_slip,
            maze=maze,
            partial_obs_radius=partial_obs_radius,
        )
        env_state_dim = env.get_state_dim()
        if state_dim is not None:
            import warnings

            warnings.warn(
                "build_for_env(state_dim=...) is deprecated; state dimensions "
                "are derived from the environment",
                DeprecationWarning,
                stacklevel=2,
            )
            if state_dim != env_state_dim:
                raise ValueError(
                    f"state_dim={state_dim} does not match environment dimension "
                    f"{env_state_dim}"
                )
        cycle = cls.build(
            env=env, seed=seed,
            use_mlp=use_mlp, use_continuous=use_continuous,
            gprime_b_time=0.050 if use_mlp else 0.020,
            observers=observers,
            interventions=interventions,
            trace_collector=trace_collector,
            clock=clock,
        )
        return cycle
