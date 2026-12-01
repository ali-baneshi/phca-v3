"""Historical static test of the quarantined level-four benchmark."""

from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


class TestContinualLearningContracts:
    def test_benchmark_level4_calls_on_task_boundary(self):
        src = (_SCRIPTS / "benchmark_level4.py").read_text(encoding="utf-8")
        assert "on_task_boundary" in src
        assert "cycle.on_task_boundary(task.task_id)" in src
