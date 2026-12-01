"""Evaluation layer: interventions, traces, and the grid search helper.

Benchmark harnesses that produced Φ-IQ reports were moved to ``attic/`` in
favour of the ``phca bench`` command.
"""

from phca.evaluation.interventions import InterventionConfig
from phca.evaluation.trace import (
    CycleTraceRecord,
    TraceCollector,
    summarize_action_selection,
)

__all__ = [
    "CycleTraceRecord",
    "InterventionConfig",
    "TraceCollector",
    "summarize_action_selection",
]
