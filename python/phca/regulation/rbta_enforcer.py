"""
PHCA v3.0 — RBTA Constraint Enforcer (Python).

Implements v3.0 §2.1 Definition 2.2 (Constraint Enforcer),
Definition 2.3 (Enforcement Status), and Theorem 2.1 / Theorem 3.1 (Composition).

Pure Python implementation for Phase 3.1. Rust FFI version deferred to Phase 3.2.

Audit Decision O-1: Use Python for Phase 3.1 to eliminate FFI overhead.
"""

from __future__ import annotations

from dataclasses import replace
from enum import Enum, auto
from numbers import Integral
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from phca.config import ConstraintViolation, ResourceBounds, resource_value


class BoundType(Enum):
    """Types of resource bounds that can be violated (v3.0 §2.1 Definition 2.2).

    Values match the string convention used in ConstraintViolation.bound_type.
    """
    TIME = "TIME"
    MEMORY = "MEM"
    ENERGY = "ENERGY"
    ENTROPY_FLOOR = "ENTROPY"
    SENSOR_FAILURE = "SENSOR"


class EnforcerAction(Enum):
    """Aggregate enforcement status for a cycle (v3.0 §2.1 Definition 2.3).

    - CONTINUE: All bounds satisfied — continue normal operation.
    - INTERRUPT: Warning-level violation — interrupt current module, continue cycle.
    - TERMINATE: Critical violation — terminate the current cognitive cycle.
    """
    CONTINUE = auto()
    INTERRUPT = auto()
    TERMINATE = auto()


class RBTAEnforcer:
    """RBTA constraint enforcer for a complete cognitive cycle.

    Checks per-module resource bounds (time, memory, energy, entropy floor)
    and aggregate sensor failure count. Phase 3.1: flat per-module checks.
    Phase 3.2+: composition tree for SEQUENCE/PARALLEL verification.

    ``timing_independent`` disables wall-clock and time-derived energy checks
    for reproducible experiments. Memory, entropy, sensor failure and the
    world model's operation-count energy estimate remain checked.

    v3.0 References:
        - §2.1 Definition 2.2: Resource bounds B_X
        - §2.1 Definition 2.3: Enforcement status (Continue/Interrupt/Terminate)
        - §2.1 Theorem 2.1: Corrected SEQUENCE time = sum(time_i) + tau_comp
        - §2.1 Theorem 3.1: Corrected PARALLEL time = max(time_i) + tau_sync
    """

    def __init__(self, module_bounds: Dict[str, ResourceBounds]):
        """Initialize enforcer with per-module resource bounds.

        Args:
            module_bounds: Mapping from module_id (e.g., "ASI", "G'") to
                ResourceBounds for that module.
        """
        self._bounds: Dict[str, ResourceBounds] = {}
        for module_id, bounds in module_bounds.items():
            self.update_bounds(module_id, bounds)
        self._asi_failure_limit: int = 5  # default from v3.0 Patch B
        self.timing_independent = False

    @property
    def asi_failure_limit(self) -> int:
        return self._asi_failure_limit

    @asi_failure_limit.setter
    def asi_failure_limit(self, value: int) -> None:
        if not self._valid_count(value) or value == 0:
            raise ValueError("asi_failure_limit must be positive and integral")
        self._asi_failure_limit = int(value)

    @staticmethod
    def _valid_count(value: object) -> bool:
        return isinstance(value, Integral) and resource_value(value) is not None

    def check_cycle(
        self,
        runtime_log: Dict[str, float],
        memory_log: Dict[str, float],
        energy_log: Dict[str, float],
        belief_entropies: Dict[str, float],
        sensor_failure_count: int,
        asi_failure_limit: Optional[int] = None,
        composition_tree: Optional[Dict] = None,
        warmup: bool = False,
    ) -> Tuple[List[ConstraintViolation], EnforcerAction]:
        """Check all resource bounds for the current cognitive cycle.

        Args:
            runtime_log: Measured runtime (seconds) per module_id.
                A missing module_id omits that measurement.
            memory_log: Measured memory (bytes) per module_id.
            energy_log: Measured energy (estimated Joules) per module_id.
            belief_entropies: Current belief entropy H(beliefs) per module_id.
            sensor_failure_count: Number of consecutive ASI sensor failures.
            asi_failure_limit: Nonnegative integer override, including zero for
                small sensor arrays. None selects the positive configured default.
            composition_tree: HPM composition tree for SEQUENCE/PARALLEL checks.
                Phase 3.1: None (deferred to Phase 3.2).
            warmup: Skip TIME and ENERGY bounds for the first cycle. Lazy
                imports and code generation make cycle 0 an order of magnitude
                slower than steady state; charging that to the cognitive
                workload makes behavior depend on process warmth. Memory,
                entropy, and sensor bounds remain enforced.

        Returns:
            Tuple of (violations, action):
                violations: List of ConstraintViolation detected.
                action: EnforcerAction (Continue/Interrupt/Terminate).
        """
        violations: List[ConstraintViolation] = []
        limit = asi_failure_limit if asi_failure_limit is not None else self._asi_failure_limit
        if not self._valid_count(limit):
            raise ValueError("asi_failure_limit override must be a non-negative integer")

        for module_id, bounds in self._bounds.items():
            # Missing keys are intentionally omitted measurements. Explicit None,
            # non-numeric values, NaN, and infinities are invalid active readings.
            if (
                bounds.B_time is not None
                and not warmup
                and not self.timing_independent
                and module_id in runtime_log
            ):
                runtime = resource_value(runtime_log[module_id])
                if runtime is None:
                    violations.append(self._invalid_measurement_violation(
                        module_id, BoundType.TIME.value, bounds.B_time,
                    ))
                elif runtime > bounds.B_time:
                    violations.append(ConstraintViolation(
                        module_id=module_id,
                        bound_type=BoundType.TIME.value,
                        measured=float(runtime),
                        allowed=bounds.B_time,
                    ))

            if bounds.B_mem is not None and module_id in memory_log:
                memory = resource_value(memory_log[module_id])
                if memory is None:
                    violations.append(self._invalid_measurement_violation(
                        module_id, BoundType.MEMORY.value, bounds.B_mem,
                    ))
                elif memory > bounds.B_mem:
                    violations.append(ConstraintViolation(
                        module_id=module_id,
                        bound_type=BoundType.MEMORY.value,
                        measured=float(memory),
                        allowed=bounds.B_mem,
                    ))

            energy_active = (
                bounds.B_energy is not None
                and not warmup
                and (not self.timing_independent or module_id == "G'")
            )
            if energy_active and module_id in energy_log:
                energy = resource_value(energy_log[module_id])
                if energy is None:
                    violations.append(self._invalid_measurement_violation(
                        module_id, BoundType.ENERGY.value, bounds.B_energy,
                    ))
                elif energy > bounds.B_energy:
                    violations.append(ConstraintViolation(
                        module_id=module_id,
                        bound_type=BoundType.ENERGY.value,
                        measured=float(energy),
                        allowed=bounds.B_energy,
                    ))

            if bounds.entropy_floor is not None and module_id in belief_entropies:
                entropy = resource_value(belief_entropies[module_id])
                if entropy is None:
                    violations.append(self._invalid_measurement_violation(
                        module_id, BoundType.ENTROPY_FLOOR.value, bounds.entropy_floor,
                    ))
                elif entropy < bounds.entropy_floor:
                    violations.append(ConstraintViolation(
                        module_id=module_id,
                        bound_type=BoundType.ENTROPY_FLOOR.value,
                        measured=float(entropy),
                        allowed=bounds.entropy_floor,
                    ))

        # Check ASI sensor failure limit (v3.0 Patch B)
        if not self._valid_count(sensor_failure_count):
            violations.append(self._invalid_measurement_violation(
                "ASI", BoundType.SENSOR_FAILURE.value, float(limit),
            ))
        elif sensor_failure_count > limit:
            violations.append(ConstraintViolation(
                module_id="ASI",
                bound_type=BoundType.SENSOR_FAILURE.value,
                measured=float(sensor_failure_count),
                allowed=float(limit),
            ))

        # Composition tree check (Phase 3.2+)
        if composition_tree is not None:
            self._check_composition_tree(
                composition_tree, runtime_log, energy_log, violations, warmup=warmup
            )

        # Determine action based on violation severity
        action = self._classify_action(violations)
        return (violations, action)

    @staticmethod
    def _is_finite_scalar(value: Any) -> bool:
        try:
            return bool(np.isfinite(float(value)))
        except (TypeError, ValueError, OverflowError):
            return False

    @staticmethod
    def _invalid_measurement_violation(
        module_id: str, bound_type: str, allowed: Optional[float],
    ) -> ConstraintViolation:
        return ConstraintViolation(
            module_id=module_id,
            bound_type=bound_type,
            measured=None,
            allowed=allowed,
            reason="invalid_measurement",
        )

    # ── Internal Methods ─────────────────────────────────────

    def _classify_action(self, violations: List[ConstraintViolation]) -> EnforcerAction:
        """Classify aggregate enforcement action (v3.0 §2.1 Definition 2.3).

        Count-based with a severity override: any critical-severity violation
        (severity > 0.8) triggers immediate TERMINATE regardless of count.
        Otherwise: 0→CONTINUE, 1-2→INTERRUPT, 3+→TERMINATE.

        The severity-weighted sum approach was removed in 2026-07-11 because
        the severity formula was direction-blind (only handled "over" violations)
        and silently zeroed ENTROPY floor violations, breaking A3 enforcement.
        Count-based is direction-agnostic and provably correct for all bound types.
        """
        if not violations:
            return EnforcerAction.CONTINUE

        max_sev = max(v.severity for v in violations)
        if max_sev > 0.8:
            return EnforcerAction.TERMINATE

        count = len(violations)
        if count >= 3:
            return EnforcerAction.TERMINATE
        elif count >= 1:
            return EnforcerAction.INTERRUPT
        else:
            return EnforcerAction.CONTINUE

    def _check_composition_tree(
        self,
        tree: Dict,
        runtime_log: Dict[str, float],
        energy_log: Dict[str, float],
        violations: List[ConstraintViolation],
        warmup: bool = False,
    ) -> None:
        """Check composite resource bounds via HPM composition tree.

        Implements v3.0 Theorem 2.1 (corrected SEQUENCE) and Theorem 3.1 (PARALLEL).

        Recipe:
            SEQUENCE:  B_time = sum(child_time) + τ_comp (τ_comp = 1ms)
                       B_mem  = max(child_mem) + δ_shared (δ_shared = 1KB)
            PARALLEL:  B_time = max(child_time) + τ_sync (τ_sync = 2ms)
                       B_mem  = sum(child_mem) + δ_comm  (δ_comm = 2KB)

        Args:
            tree: Composition tree node with format:
                {"type": "SEQUENCE" | "PARALLEL",
                 "children": [module_id_str | nested_tree_dict, ...],
                 "bounds": ResourceBounds (composite bound)}
            runtime_log: Measured runtimes per module.
            violations: Shared violation list (appended in-place).
        """
        TAU_COMP = 0.001   # 1ms composition overhead
        TAU_SYNC = 0.002   # 2ms synchronization overhead

        op = tree.get("type", "SEQUENCE")
        children = tree.get("children", [])
        tree_bounds = tree.get("bounds")

        if not children:
            return

        # Collect child runtimes and energies
        child_times = []
        child_energies = []
        for child in children:
            if isinstance(child, dict):
                # Nested composition tree — recurse
                self._check_composition_tree(
                    child, runtime_log, energy_log, violations, warmup=warmup
                )
                # For the parent check, compute the child's composite time and energy
                child_times.append(self._compute_subtree_runtime(child, runtime_log))
                child_energies.append(self._compute_subtree_energy(child, energy_log))
            elif isinstance(child, str):
                # Leaf module — look up runtime from runtime_log and
                # energy from energy_log (GAP-001/GAP-004 fix: energy_log
                # contains estimated Joules, runtime_log contains seconds).
                child_times.append(self._composite_measurement(
                    runtime_log, child, BoundType.TIME.value, violations,
                ))
                child_energies.append(self._composite_measurement(
                    energy_log, child, BoundType.ENERGY.value, violations,
                ))

        if not child_times:
            return

        # Compute composite time and energy based on composition type
        if op == "SEQUENCE":
            total_time = sum(child_times) + TAU_COMP
            total_energy = sum(child_energies) + 0.001  # ε_overhead = 1mJ
        elif op == "PARALLEL":
            # PARALLEL: sum for Energy (both threads consume concurrently),
            #          max for Time (concurrent execution, worst-case dominates).
            total_time = max(child_times) + TAU_SYNC
            total_energy = sum(child_energies) + 0.002  # ε_comm = 2mJ
        else:
            # Unknown operator — skip check
            return

        # Check against composite bounds
        if tree_bounds is not None:
            # Time check
            bound = self._composite_bound(
                tree_bounds, "B_time", f"composite:{tree.get('id', op)}",
                BoundType.TIME.value, violations,
            )
            if (
                bound is not None
                and not warmup
                and not self.timing_independent
                and total_time > bound
            ):
                violations.append(ConstraintViolation(
                    module_id=f"composite:{tree.get('id', op)}",
                    bound_type=BoundType.TIME.value,
                    measured=total_time,
                    allowed=bound,
                ))
            # Energy check (v3.0 §2.1.1 Def 3.6)
            energy_bound = self._composite_bound(
                tree_bounds, "B_energy", f"composite:{tree.get('id', op)}",
                BoundType.ENERGY.value, violations,
            )
            if (
                energy_bound is not None
                and not warmup
                and not self.timing_independent
                and total_energy > energy_bound
            ):
                violations.append(ConstraintViolation(
                    module_id=f"composite:{tree.get('id', op)}",
                    bound_type=BoundType.ENERGY.value,
                    measured=total_energy,
                    allowed=energy_bound,
                ))

    @classmethod
    def _composite_measurement(
        cls,
        measurements: Dict[str, float],
        module_id: str,
        bound_type: str,
        violations: List[ConstraintViolation],
    ) -> float:
        """Read a composite leaf measurement without allowing NaN propagation."""
        if module_id not in measurements:
            return 0.0
        value = measurements[module_id]
        if not cls._is_finite_scalar(value):
            violations.append(cls._invalid_measurement_violation(
                module_id, bound_type, None,
            ))
            return 0.0
        return float(value)

    @classmethod
    def _composite_bound(
        cls,
        tree_bounds: Any,
        name: str,
        module_id: str,
        bound_type: str,
        violations: List[ConstraintViolation],
    ) -> Optional[float]:
        """Read a finite composite bound, preserving omitted checks."""
        if isinstance(tree_bounds, ResourceBounds):
            raw = getattr(tree_bounds, name, None)
        elif isinstance(tree_bounds, dict):
            if name not in tree_bounds:
                return None
            raw = tree_bounds[name]
        else:
            raw = tree_bounds
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            value = float("nan")
        if not np.isfinite(value) or value <= 0.0:
            violations.append(ConstraintViolation(
                module_id=module_id,
                bound_type=bound_type,
                measured=None,
                allowed=None,
                reason="invalid_bound",
            ))
            return None
        return value

    def _compute_subtree_runtime(
        self, tree: Dict, runtime_log: Dict[str, float]
    ) -> float:
        """Compute the composite runtime of a composition subtree.

        Recursive helper: mirrors the math in _check_composition_tree
        without generating violations.
        """
        TAU_COMP = 0.001
        TAU_SYNC = 0.002

        op = tree.get("type", "SEQUENCE")
        children = tree.get("children", [])

        if not children:
            return 0.0

        child_times = []
        for child in children:
            if isinstance(child, dict):
                child_times.append(self._compute_subtree_runtime(child, runtime_log))
            elif isinstance(child, str):
                child_times.append(self._finite_or_zero(runtime_log.get(child, 0.0)))

        if not child_times:
            return 0.0

        if op == "SEQUENCE":
            return sum(child_times) + TAU_COMP
        elif op == "PARALLEL":
            return max(child_times) + TAU_SYNC
        else:
            return sum(child_times)  # fallback

    def _compute_subtree_energy(
        self, tree: Dict, energy_log: Dict[str, float]
    ) -> float:
        """Compute the composite energy of a composition subtree.

        Energy composition rules (v3.0 §2.1.1 Def 3.6):
          SEQUENCE: B_energy = sum(child_energy) + ε_overhead
          PARALLEL: B_energy = sum(child_energy) + ε_comm

        Note: Energy values are read from energy_log (estimated Joules per
        module), matching the key convention of _collect_runtime_log().
        """
        EPSILON_OVERHEAD = 0.001  # 1mJ
        EPSILON_COMM = 0.002      # 2mJ

        op = tree.get("type", "SEQUENCE")
        children = tree.get("children", [])

        if not children:
            return 0.0

        child_energies = []
        for child in children:
            if isinstance(child, dict):
                child_energies.append(self._compute_subtree_energy(child, energy_log))
            elif isinstance(child, str):
                # Read energy from energy_log (proper log dict containing
                # estimated Joules). Fix GAP-001/GAP-004: was reading from
                # runtime_log with bare keys, getting seconds not Joules.
                child_energies.append(self._finite_or_zero(energy_log.get(child, 0.0)))

        if not child_energies:
            return 0.0

        if op == "SEQUENCE":
            return sum(child_energies) + EPSILON_OVERHEAD
        elif op == "PARALLEL":
            return sum(child_energies) + EPSILON_COMM
        else:
            return sum(child_energies)  # fallback

    @staticmethod
    def _finite_or_zero(value: Any) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return numeric if np.isfinite(numeric) else 0.0

    def update_bounds(self, module_id: str, bounds: ResourceBounds) -> None:
        """Update bounds for a module (e.g., when new modules are registered).

        Args:
            module_id: Module identifier (e.g., "ASI", "G'").
            bounds: New resource bounds for this module.
        """
        if not isinstance(bounds, ResourceBounds):
            raise TypeError("bounds must be ResourceBounds")
        self._bounds[module_id] = replace(bounds)

    # ── Observability v4: additive public read of the bound envelope ──

    def bounds_snapshot(self) -> Dict[str, Any]:
        """Return a JSON-friendly copy of the per-module resource bounds.

        Used by the Cognitive Flow and Retention tabs to render measured-vs-bound
        bars. Pure read — never mutates enforcement state.
        """
        out: Dict[str, Any] = {}
        for module_id, b in self._bounds.items():
            out[module_id] = {
                "time": getattr(b, "B_time", None),
                "mem": getattr(b, "B_mem", None),
                "energy": getattr(b, "B_energy", None),
            }
        return out
