"""Static architecture contract tests (Track B).

Encodes the contract map from docs/static_audit_2026-07-07.md.
Known G5 gaps use xfail so CI stays green while debt remains visible.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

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
        src = (_PHCA / "regulation" / "rbta_enforcer.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        parent_map: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parent_map[child] = node
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test_str = ast.dump(node.test)
                if "PARALLEL" in test_str:
                    body_src = ast.get_source_segment(src, node) or ""
                    assert "sum(child_energies)" in body_src, \
                        "PARALLEL energy must use sum, not max"
                    assert "max(child_times)" in body_src, \
                        "PARALLEL time must use max"
                    return
        pytest.fail("PARALLEL branch not found in rbta_enforcer.py")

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
