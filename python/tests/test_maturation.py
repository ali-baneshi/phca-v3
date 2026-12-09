"""Maturation plan v2 verification tests (Tracks C, D, F, G, H)."""

from __future__ import annotations

import numpy as np

from phca.core.cycle import CognitiveCycle


class TestTrackCognitiveCore:
    def test_cycle_latency_under_whitepaper_budget(self):
        cycle = CognitiveCycle.build_for_env(size=5, seed=42, use_mlp=True)
        for _ in range(50):
            cycle.step()
        latencies = [m.latency_ms for m in cycle.metrics_history]
        assert float(np.mean(latencies)) < 500.0
        assert float(np.percentile(latencies, 99)) < 500.0
