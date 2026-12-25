"""Config-driven intervention points for causal ablations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


CANONICAL_STAGE_ORDER = [
    "sanitize",
    "memory_write",
    "prediction",
    "regulation",
    "rbta_preflight",
    "action",
    "feedback",
    "rbta_post",
]

MINIMAL_STAGE_ORDER = [
    "sanitize",
    "action",
    "feedback",
]

DESYNC_STAGE_ORDER = [
    "sanitize",
    "memory_write",
    "regulation",
    "prediction",
    "rbta_preflight",
    "action",
    "feedback",
    "rbta_post",
]
TIE_POLICIES = ("defer", "random", "first")
TIE_TOLERANCE = 1e-9


@dataclass
class InterventionConfig:
    """Single place to configure module enables and cycle variants.

    Default state: ``disable_blended_scorer=True`` — GridWorld action selection
    uses BFS/Manhattan geometry and observed-frontier exploration rather than
    prediction-scored evaluation.
    Set ``disable_blended_scorer=False`` to enable prediction-scored selection.
    """

    enable_prediction: bool = True
    enable_mdim: bool = True
    enable_apc: bool = True
    enable_m2: bool = True
    enable_gprime_learn: bool = True
    disable_task_lock: bool = False
    disable_blended_scorer: bool = True
    stage_order: Optional[List[str]] = None
    minimal_cycle: bool = False
    resource_policy: str = "time"  # time | energy | memory
    prediction_mode: str = "normal"  # normal | zero | scramble
    candidate_prediction_mode: str = "normal"
    rbta_energy_scale: float = 1.0  # <1 tightens energy bounds for RBTA variants
    # How to choose when candidate scores are equal within TIE_TOLERANCE.
    # "first" reproduces the historical index-order behaviour, which always
    # selected MOVE_N on flat scores; "random" samples among the tied
    # candidates from a per-cycle seeded RNG; "defer" falls back to the
    # geometric planner when one exists.
    tie_policy: str = "defer"
    random_selector: bool = False
    frontier_fallback: bool = False

    def __post_init__(self) -> None:
        if self.tie_policy not in TIE_POLICIES:
            raise ValueError(
                f"tie_policy must be one of {TIE_POLICIES}, got {self.tie_policy!r}"
            )

    def apply_causal_fairness(self) -> "InterventionConfig":
        """Bypass the GridWorld task lock for intervention experiments."""
        self.disable_task_lock = True
        return self

    def effective_stage_order(self) -> List[str]:
        """Ablation / experiment metadata only — not a runtime stage dispatcher.

        ``CognitiveCycle`` does **not** call this method. The only stage-order
        effect honored at runtime is the prediction↔regulation swap when
        ``stage_order == DESYNC_STAGE_ORDER`` (see ``cycle.py``).
        """
        if self.minimal_cycle:
            return list(MINIMAL_STAGE_ORDER)
        if self.stage_order is not None:
            return list(self.stage_order)
        return list(CANONICAL_STAGE_ORDER)

    @classmethod
    def no_prediction(cls) -> "InterventionConfig":
        return cls(enable_prediction=False)

    @classmethod
    def no_drives(cls) -> "InterventionConfig":
        return cls(enable_mdim=False)

    @classmethod
    def desynchronized(cls) -> "InterventionConfig":
        return cls(stage_order=list(DESYNC_STAGE_ORDER))

    @classmethod
    def minimal(cls) -> "InterventionConfig":
        return cls(minimal_cycle=True)

    @classmethod
    def from_ablation_dict(cls, d: dict, *, causal_fair: bool = False) -> "InterventionConfig":
        """Build from experiment manifest ablation block."""
        retired = {
            "confidence_gated_selector", "confidence_gated_warmup_cycles",
            "confidence_gated_threshold", "confidence_gated_window",
            "confidence_gated_min_samples", "adaptive_confidence_gating",
            "agreement_gating", "agreement_window", "agreement_threshold",
            "before_blended_warmup_cycles", "calibration_probe_interval",
            "calibration_probe_samples", "calibration_min_threshold",
            "calibration_max_threshold", "enable_m3_write", "enable_consolidation",
            "enable_attention", "enable_tspl", "disable_planning_grid",
        }.intersection(d)
        if retired:
            raise ValueError(f"retired intervention options: {', '.join(sorted(retired))}")
        cfg = cls(
            enable_prediction=d.get("enable_prediction", True),
            enable_mdim=d.get("enable_mdim", True),
            enable_apc=d.get("enable_apc", True),
            enable_m2=d.get("enable_m2", True),
            enable_gprime_learn=d.get("enable_gprime_learn", True),
            disable_task_lock=d.get("disable_task_lock", False),
            disable_blended_scorer=d.get("disable_blended_scorer", True),
            minimal_cycle=d.get("minimal_cycle", False),
            stage_order=d.get("stage_order"),
            resource_policy=d.get("resource_policy", "time"),
            prediction_mode=d.get("prediction_mode", "normal"),  # normal | zero | scramble
            candidate_prediction_mode=d.get("candidate_prediction_mode", "normal"),
            rbta_energy_scale=float(d.get("rbta_energy_scale", 1.0)),
            tie_policy=d.get("tie_policy", "defer"),
            random_selector=bool(d.get("random_selector", False)),
            frontier_fallback=bool(d.get("frontier_fallback", False)),
        )
        if causal_fair or not cfg.enable_prediction or cfg.minimal_cycle:
            cfg.apply_causal_fairness()
        return cfg

    def label(self) -> str:
        parts = []
        if self.minimal_cycle:
            return "minimal_cycle"
        if not self.enable_prediction:
            parts.append("no_pred")
        if not self.enable_mdim:
            parts.append("no_mdim")
        if self.stage_order == DESYNC_STAGE_ORDER:
            parts.append("desync")
        if self.prediction_mode != "normal":
            parts.append(f"pred_{self.prediction_mode}")
        if self.resource_policy != "time":
            parts.append(f"rbta_{self.resource_policy}")
        return "_".join(parts) if parts else "full"


def action_selection_interpretation(
    interventions: Optional[InterventionConfig] = None,
    *,
    environment: str = "gridworld",
) -> dict:
    """Describe the configured selector without treating it as an outcome."""
    iv = interventions or InterventionConfig()
    if environment != "gridworld":
        return {
            "action_selection_mode": "environment_specific",
            "disable_blended_scorer": bool(iv.disable_blended_scorer),
            "confidence_gated_selector": False,
            "interpretation_caveat": (
                "Continuous MPC consults predictions when applicable."
            ),
        }
    if iv.random_selector:
        return {
            "action_selection_mode": "uniform_random",
            "disable_blended_scorer": bool(iv.disable_blended_scorer),
            "confidence_gated_selector": False,
            "interpretation_caveat": "Discrete candidate actions are sampled uniformly.",
        }
    if iv.disable_blended_scorer:
        return {
            "action_selection_mode": "pure_geometry_default",
            "disable_blended_scorer": True,
            "confidence_gated_selector": False,
            "interpretation_caveat": (
                "GridWorld uses geometry and observed-frontier exploration. "
                "Use --selector learned for the experimental prediction-scored path."
            ),
        }
    return {
        "action_selection_mode": "blended_opt_in",
        "disable_blended_scorer": False,
        "confidence_gated_selector": False,
        "interpretation_caveat": (
            "Blended G′-scored discrete selection active (opt-in); ties can "
            "still defer to the geometric planner."
        ),
    }
