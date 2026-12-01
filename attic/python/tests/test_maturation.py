"""Historical test of the quarantined forgetting metric."""

import pytest

from phca.evaluation.metrics.forgetting import forgetting_rate


class TestTrackPhiIQHonesty:
    def test_transfer_efficiency_not_forgetting(self):
        """G4: proxy must not be confused with cross-task retention."""
        adapt, pred = 0.8, 0.7
        proxy = adapt * pred
        forgetting = forgetting_rate({0: -0.5, 1: 0.1})
        assert forgetting != proxy
        assert proxy == pytest.approx(0.56)
