"""Historical cycle test for the quarantined ensemble model."""

from phca.core.cycle import CognitiveCycle
from phca.evaluation.interventions import InterventionConfig


class TestCognitiveCycleBuild:
    def test_build_deep_ensemble_prediction_mode(self):
        """prediction_mode=deep_ensemble should build a probabilistic MLP ensemble."""
        cfg = InterventionConfig(prediction_mode="deep_ensemble")
        cycle = CognitiveCycle.build_for_env(
            size=5, seed=42, use_mlp=True, interventions=cfg,
        )
        assert cycle.gprime.uncertainty_snapshot()["kind"] == "mlp_ensemble"
        assert cycle.gprime.position_dim == 25
