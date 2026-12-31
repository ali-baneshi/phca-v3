"""
PHCA v3.0 — Shared Configuration & Data Types.

Implements the core data types from Blueprint Appendix D.1.
These types flow through every module in the cognitive cycle.

Cross-ref: v3.0 Blueprint §B, Appendix D.1
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite
from numbers import Real
from typing import Optional, Union


# ── Action Space Types (Phase 6 — continuous-action unlock) ────


@dataclass(frozen=True)
class DiscreteSpace:
    """Discrete action space with `n` mutually-exclusive actions."""

    n: int


@dataclass(frozen=True)
class ContinuousSpace:
    """Continuous action space: a real vector in [low, high]^dim.

    `low`/`high` are broadcastable to shape (dim,). Used by the MPC-style
    continuous action selector (Phase 6 / A2) to sample candidate actions.
    """

    low: np.ndarray
    high: np.ndarray
    dim: int


ActionSpace = Union[DiscreteSpace, ContinuousSpace]


def discrete_space(n: int) -> DiscreteSpace:
    return DiscreteSpace(n=n)


def continuous_space(low, high, dim: int) -> ContinuousSpace:
    return ContinuousSpace(
        low=np.broadcast_to(np.asarray(low, dtype=np.float32), (dim,)).copy(),
        high=np.broadcast_to(np.asarray(high, dtype=np.float32), (dim,)).copy(),
        dim=dim,
    )


class ASIStatus(Enum):
    """ASI sanitization result status."""
    OK = auto()
    PARTIAL_FAILURE = auto()
    SENSOR_FAILURE = auto()


class StreamID(Enum):
    """TSPL stream identifiers (v3.0 §3.1)."""
    P_STREAM = "procedural"


class DriveID(Enum):
    """MDIM drive identifiers (v3.0 §3.3)."""
    D1 = "prediction_error"
    D2 = "criticality"
    D3 = "competence"
    D4 = "epistemic_curiosity"
    D5 = "energy_efficiency"
    D6 = "empowerment"


# ── Core Data Types ───────────────────────────────────────────


@dataclass
class StateVector:
    """
    Canonical state representation flowing through the system.

    Attributes:
        values: float32 array of dimension d
        precision: per-element precision p_i (same dimension as values)
        timestamp: monotonic cycle counter
        grounding_level: 0 (raw), 1 (feature), 2 (semantic — Phase 3.2+)
    """
    values: np.ndarray
    precision: np.ndarray
    timestamp: float = 0.0
    grounding_level: int = 1

    def __post_init__(self):
        if self.values.shape != self.precision.shape:
            raise ValueError(
                f"values shape {self.values.shape} != precision shape {self.precision.shape}"
            )

    @property
    def dim(self) -> int:
        return self.values.shape[0]

    def to_bytes(self) -> bytes:
        """Serialize state vector to bytes for SQLite BLOB storage (M3 dependency)."""
        data = {
            "values": self.values.tolist(),
            "precision": self.precision.tolist(),
            "timestamp": self.timestamp,
        }
        try:
            import orjson
            return orjson.dumps(data)
        except ImportError:
            import json
            return json.dumps(data).encode()

    @classmethod
    def from_bytes(cls, data: bytes) -> StateVector:
        """Deserialize state vector from bytes (M3 dependency)."""
        try:
            import orjson
            parsed = orjson.loads(data)
        except ImportError:
            import json
            parsed = json.loads(data.decode())
        # remove grounding_level if present (legacy serialization) — G-018
        parsed.pop("grounding_level", None)
        return cls(
            values=np.array(parsed["values"], dtype=np.float32),
            precision=np.array(parsed["precision"], dtype=np.float32),
            timestamp=parsed["timestamp"],
        )




def resource_value(value: object) -> float | None:
    """Normalize nonnegative real scalars; never coerce strings, flags or arrays."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if isfinite(numeric) and numeric >= 0 else None


@dataclass
class ResourceBounds:
    """
    Resource bound vector ρ for a module (v3.0 §2.1 Definition 2.1).

    Attributes:
        B_time: max runtime per cycle (seconds)
        B_mem: max memory (bytes)
        B_energy: max energy (Joules, estimated from FLOPs)
        entropy_floor: minimum acceptable H(beliefs) — A3 enforcement
    """
    B_time: Optional[float]
    B_mem: Optional[float]
    B_energy: Optional[float]
    entropy_floor: Optional[float] = 0.01  # None disables the entropy check

    def __post_init__(self):
        for name, value, minimum, relation in (
            ("B_time", self.B_time, 0.0, "positive"),
            ("B_mem", self.B_mem, 0.0, "positive"),
            ("B_energy", self.B_energy, 0.0, "positive"),
            ("entropy_floor", self.entropy_floor, 0.0, "non-negative"),
        ):
            if value is None:
                continue
            numeric = resource_value(value)
            if numeric is None:
                raise ValueError(f"{name} must be finite and {relation} or None")
            if relation == "positive" and numeric <= minimum:
                raise ValueError(f"{name} must be positive, got {value}")
            setattr(self, name, numeric)


@dataclass
class GoalVector:
    """
    Goal representation generated by MDIM (v3.0 §3.3).

    Attributes:
        drive_id: D1–D6 (0–5)
        target_state: desired state (may be partial)
        tolerance: acceptable deviation from target
        creation_cycle: when this goal was created
        priority: from softmax weight
    """
    drive_id: int
    target_state: StateVector | None = None
    tolerance: float = 0.1
    creation_cycle: int = 0
    priority: float = 0.0

    @property
    def drive_name(self) -> str:
        drives = list(DriveID)
        if 1 <= self.drive_id <= len(drives):
            return drives[self.drive_id - 1].value
        return f"unknown_drive_{self.drive_id}"


@dataclass
class ConstraintViolation:
    """
    A constraint violation detected by the RBTA enforcer.

    Attributes:
        module_id: which module violated its bound
        bound_type: which resource bound was violated
        measured: the measured value
        allowed: the maximum allowed value
        severity: violation magnitude (0-1); 0=barely over, 1=far over
    """
    module_id: str
    bound_type: str  # "TIME", "MEM", "ENERGY", "ENTROPY", "SENSOR"
    measured: Optional[float]
    allowed: Optional[float]
    severity: float = 0.5
    reason: Optional[str] = None

    def __post_init__(self):
        # Severity = normalised absolute deviation from bound, direction-agnostic.
        # Works for both "over" (TIME/MEM/ENERGY/SENSOR: measured > allowed) and
        # "under" (ENTROPY: measured < allowed) violations.
        if self.reason is not None or self.measured is None or self.allowed is None:
            self.severity = 1.0
            return
        if not np.isfinite(self.measured) or not np.isfinite(self.allowed):
            self.severity = 1.0
            self.reason = "invalid_measurement"
            return
        if self.allowed > 0:
            ratio = abs(self.measured - self.allowed) / max(self.allowed, 1e-9)
            self.severity = float(np.clip(ratio / 5.0, 0.0, 1.0))
        else:
            self.severity = 0.0


# ── Default Configurations ────────────────────────────────────

DEFAULT_MODULE_BOUNDS: dict[str, ResourceBounds] = {
    "ASI": ResourceBounds(B_time=0.010, B_mem=100_000, B_energy=10.0, entropy_floor=0.0),
    "WM": ResourceBounds(B_time=0.010, B_mem=50_000, B_energy=5.0, entropy_floor=0.0),
    "G'": ResourceBounds(B_time=0.040, B_mem=1000_000, B_energy=50.0),
    "PE": ResourceBounds(B_time=0.300, B_mem=200_000, B_energy=20.0, entropy_floor=0.0),
    "PEU": ResourceBounds(B_time=0.010, B_mem=10_000, B_energy=1.0, entropy_floor=0.0),
    "MDIM": ResourceBounds(B_time=0.200, B_mem=100_000, B_energy=10.0),
    "CR": ResourceBounds(B_time=0.010, B_mem=50_000, B_energy=5.0, entropy_floor=0.0),
    "HPM": ResourceBounds(B_time=0.005, B_mem=50_000, B_energy=5.0, entropy_floor=0.0),
    "ACTION": ResourceBounds(B_time=0.030, B_mem=10_000, B_energy=10.0, entropy_floor=0.0),
    "ENV": ResourceBounds(B_time=0.005, B_mem=10_000, B_energy=1.0, entropy_floor=0.0),
}

# Cycle timing constants (seconds)
CYCLE_TARGET = 0.500       # 500ms target
T_COMP = 0.001             # 1ms composition overhead
T_SYNC = 0.002             # 2ms synchronization overhead

# PER (Prioritized Experience Replay) constants
PER_ALPHA = 0.6            # prioritization exponent (0=uniform, 1=full priority)
PER_BETA_INIT = 0.4        # initial importance-sampling correction
PER_BETA_FINAL = 1.0       # final IS correction (fully unbiased)
PER_BETA_ANNEAL_STEPS = 100_000  # cycles to anneal beta from init to final
PER_EPSILON = 0.01         # floor for priority (keeps stale episodes sampleable)

# Φ (criticality-proxy) constants
CRITICALITY_SETPOINT = 0.5
DEFAULT_INPUT_SENSITIVITY = 1.0
INPUT_SENSITIVITY_MAX = 10.0

# Backward-compatible aliases. These names referred to raw input sensitivity,
# not the post-arctan Φ value.
PHI_TARGET = DEFAULT_INPUT_SENSITIVITY
PHI_MAX = INPUT_SENSITIVITY_MAX
