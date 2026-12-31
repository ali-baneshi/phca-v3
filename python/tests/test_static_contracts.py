"""Static architecture contract tests (Track B).

Encodes the contract map from docs/static_audit_2026-07-07.md.
Known G5 gaps use xfail so CI stays green while debt remains visible.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from phca.regulation.rbta_enforcer import EnforcerAction, RBTAEnforcer

_REPO = Path(__file__).resolve().parents[2]
_PHCA = _REPO / "python" / "phca"
_SCRIPTS = _REPO / "scripts"


def _python_sources_under(root: Path) -> list[Path]:
    return [p for p in root.rglob("*.py") if "__pycache__" not in str(p)]


def _grep_callers(symbol: str, *, exclude_def: Path) -> list[str]:
    """Return paths that invoke ``symbol`` (not mere string mentions)."""
    pattern = f".{symbol}("
    hits: list[str] = []
    search_roots = [_REPO / "python" / "phca", _SCRIPTS]
    for root in search_roots:
        for path in _python_sources_under(root):
            if path == exclude_def:
                continue
            text = path.read_text(encoding="utf-8")
            if pattern in text:
                hits.append(str(path.relative_to(_REPO)))
    return hits


class TestReplayArchitecture:
    def test_gprime_internal_replay_buffer_documented_capacity(self):
        src = (_PHCA / "world_model" / "mlp.py").read_text(encoding="utf-8")
        assert "replay_capacity" in src
        assert "_replay_buffer" in src

class TestEnergyComposition:
    """PARALLEL energy must be sum (not max) per v3.0 §2.1.1 Def 3.6 (D-142)."""

    def test_rbta_parallel_energy_is_sum(self):
        tree = {
            "type": "PARALLEL", "children": ["A", "B"],
            "bounds": {"B_time": 1.9, "B_energy": 5.0},
        }
        faults, action = RBTAEnforcer({}).check_cycle(
            runtime_log={"A": 1.0, "B": 2.0}, memory_log={},
            energy_log={"A": 3.0, "B": 4.0}, belief_entropies={},
            sensor_failure_count=0, composition_tree=tree,
        )
        assert action == EnforcerAction.INTERRUPT
        assert len(faults) == 2
        assert {fault.bound_type: fault.measured for fault in faults} == pytest.approx({
            "TIME": 2.002, "ENERGY": 7.002,
        })

    def test_hpm_parser_parallel_energy_is_sum(self):
        src = (_PHCA / "hpm" / "parser.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test_str = ast.dump(node.test)
                if "PARALLEL" in test_str:
                    body_src = ast.get_source_segment(src, node) or ""
                    assert "sum(c.get(" in body_src and "B_energy" in body_src, \
                        "HPM PARALLEL energy must use sum, not max"
                    return
        pytest.fail("PARALLEL branch not found in hpm/parser.py")
