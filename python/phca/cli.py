"""Command line interface for the PHCA cognitive cycle.

    phca run     --env grid --cycles 100 --seed 0
    phca bench   --sizes 5,10 --seeds 0-29 --selectors geometry,learned,random
    phca replay  --session result.json

``--out`` writes a JSON document. Its ``summary`` (run) and ``rows`` and
``aggregate`` (bench) blocks are deterministic for a fixed seed and software
environment; its ``timing`` block is not.

``replay`` re-prints a stored result. It does not execute the cycle again.

Exit codes: 0 success, 1 unexpected failure, 2 invalid usage, 3 missing extra.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import platform
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from phca.core.cycle import CognitiveCycle
from phca.evaluation.interventions import TIE_POLICIES, InterventionConfig

SCHEMA = "phca.result.v5"
ACCEPTED_SCHEMAS = (
    "phca.result.v1", "phca.result.v2", "phca.result.v3", "phca.result.v4", SCHEMA,
)
GRID_SIZES = (5, 10, 20)
SELECTORS = ("geometry", "learned", "random")
MODEL_INPUTS = ("normal", "scrambled")
LEARNING_MODES = ("on", "off")
MAX_SEED = 2**32 - 1
MAX_LIST_ENTRIES = 10_000
RESOURCE_POLICY = "timing-independent"
DISABLED_CHECKS = "wall-clock time and time-derived energy"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261202

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
EXIT_DEPENDENCY = 3

ACTION_NAMES = {0: "N", 1: "S", 2: "E", 3: "W", 4: "STAY"}


class UsageError(Exception):
    """Caller supplied something the CLI cannot honour."""


class MissingDependency(UsageError):
    """An optional extra is required for the requested environment."""


def _interventions(
    selector: str, tie_policy: str, model_input: str, learning: str = "on",
    frontier_fallback: bool = False,
) -> InterventionConfig:
    candidate_mode = "scramble" if model_input == "scrambled" else "normal"
    common = {
        "candidate_prediction_mode": candidate_mode,
        "enable_gprime_learn": learning == "on",
        "frontier_fallback": bool(frontier_fallback and selector == "learned"),
    }
    if selector == "geometry":
        return InterventionConfig(tie_policy=tie_policy, **common)
    if selector == "random":
        return InterventionConfig(random_selector=True, **common)
    return InterventionConfig(
        disable_blended_scorer=False,
        tie_policy=tie_policy,
        **common,
    )


def _build(
    env: str,
    size: int,
    seed: int,
    selector: str,
    tie_policy: str = "defer",
    model_input: str = "normal",
    partial_obs_radius: Optional[int] = None,
    learning: str = "on",
    frontier_fallback: bool = False,
) -> CognitiveCycle:
    interventions = _interventions(
        selector, tie_policy, model_input, learning, frontier_fallback,
    )
    if env == "grid":
        interventions.enable_mdim = False
        cycle = CognitiveCycle.build_for_env(
            size=size, seed=seed, interventions=interventions,
            partial_obs_radius=partial_obs_radius,
        )
    else:
        try:
            import gymnasium  # noqa: F401
        except ImportError as exc:
            raise MissingDependency(
                f"env '{env}' needs the continuous extra (pip install 'phca[continuous]'): {exc}"
            ) from exc
        cycle = CognitiveCycle.build_for_mujoco(
            env_name="Pendulum-v1", seed=seed, interventions=interventions
        )
    cycle.rbta.timing_independent = True
    return cycle


def _run_cycles(
    env: str,
    size: int,
    seed: int,
    selector: str,
    cycles: int,
    relocate_goal_every: int,
    tie_policy: str = "defer",
    model_input: str = "normal",
    partial_obs_radius: Optional[int] = None,
    learning: str = "on",
    frontier_fallback: bool = False,
) -> Tuple[CognitiveCycle, List[Any], List[int], List[Dict[str, Any]]]:
    def goal_known(environment: Any) -> bool:
        getter = getattr(environment, "get_goal_position", None)
        if callable(getter):
            return getter() is not None
        return getattr(environment, "goal_pos", None) is not None

    cycle = _build(
        env, size, seed, selector, tie_policy, model_input,
        partial_obs_radius, learning, frontier_fallback,
    )
    history: List[Any] = []
    latencies: List[int] = []
    attempts: List[Dict[str, Any]] = []
    attempt_start = 1
    arrival: Optional[int] = None
    goal = getattr(cycle.env, "goal_pos", None)
    attempt_goal_known = goal_known(cycle.env)
    attempt_goal_discovery: Optional[int] = None
    attempt_position_changes = 0
    attempt_neutral_actions = 0
    attempt_prediction_scored_before_arrival = 0
    attempt_fallback_reasons: Dict[str, int] = {}
    for index in range(1, cycles + 1):
        before_pos = getattr(cycle.env, "agent_pos", None)
        goal_known_before = goal_known(cycle.env)
        metrics = cycle.step()
        rationale = cycle.last_action_rationale
        metrics.selector_mode = str(rationale.get("selector_mode") or "unknown")
        tie = (rationale.get("score_components") or {}).get("tie_break") or {}
        metrics.tie_resolved = int(tie.get("tied_count", 0)) > 1
        metrics.goal_events = 0
        after_pos = getattr(cycle.env, "agent_pos", None)
        metrics.position_changed = before_pos is not None and after_pos != before_pos
        metrics.goal_known = goal_known(cycle.env)
        metrics.first_goal_discovery = bool(not goal_known_before and metrics.goal_known)
        metrics.prediction_scored_before_first_arrival = bool(
            metrics.selector_mode == "prediction_scored" and arrival is None
        )
        if metrics.position_changed:
            attempt_position_changes += 1
        if getattr(metrics, "action_name", "") in ("STAY", "continuous_safe_mode"):
            attempt_neutral_actions += 1
        if metrics.prediction_scored_before_first_arrival:
            attempt_prediction_scored_before_arrival += 1
        fallback = rationale.get("fallback") or rationale.get("decision_reason")
        if fallback and metrics.selector_mode in {
            "rbta_limited_fallback", "frontier_fallback", "geometry_frontier",
            "discrete_safe_mode", "continuous_safe_mode",
        }:
            key = str(fallback)
            attempt_fallback_reasons[key] = attempt_fallback_reasons.get(key, 0) + 1
        if attempt_goal_discovery is None and metrics.first_goal_discovery:
            attempt_goal_discovery = index - attempt_start + 1
        if metrics.goal_reached and arrival is None:
            metrics.goal_events = 1
            arrival = index - attempt_start + 1
            latencies.append(arrival)
        history.append(metrics)
        complete = bool(relocate_goal_every and index % relocate_goal_every == 0)
        if complete or index == cycles:
            attempts.append({
                "goal": list(goal) if goal is not None else None,
                "cycles": index - attempt_start + 1,
                "status": "success" if arrival is not None else "timeout" if complete else "censored",
                "arrival_cycle": arrival,
                "goal_known_at_attempt_start": attempt_goal_known,
                "goal_discovery_cycle": attempt_goal_discovery,
                "position_changes": attempt_position_changes,
                "stationary": attempt_position_changes == 0,
                "neutral_actions": attempt_neutral_actions,
                "prediction_scored_before_arrival": attempt_prediction_scored_before_arrival,
                "fallback_reasons": dict(sorted(attempt_fallback_reasons.items())),
            })
            if complete and index < cycles and hasattr(cycle.env, "relocate_goal"):
                cycle.env.reset()
                cycle.env.relocate_goal()
                goal = cycle.env.goal_pos
                attempt_goal_known = goal_known(cycle.env)
                attempt_goal_discovery = None
                attempt_position_changes = 0
                attempt_neutral_actions = 0
                attempt_prediction_scored_before_arrival = 0
                attempt_fallback_reasons = {}
            attempt_start = index + 1
            arrival = None
    return cycle, history, latencies, attempts


def _violation_types(history: Sequence[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for metrics in history:
        for kind, count in getattr(metrics, "violations_by_type", {}).items():
            counts[kind] = counts.get(kind, 0) + int(count)
    return dict(sorted(counts.items()))


def _summarize(
    history: Sequence[Any], latencies: Sequence[int], attempts: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    actions: Dict[str, int] = {}
    modes: Dict[str, int] = {}
    for m in history:
        name = ACTION_NAMES.get(m.action_taken, str(m.action_taken))
        actions[name] = actions.get(name, 0) + 1
        modes[m.selector_mode] = modes.get(m.selector_mode, 0) + 1

    errors = [
        float(m.prediction_error) for m in history
        if m.prediction_error is not None and math.isfinite(float(m.prediction_error))
    ]
    window = min(10, max(1, len(errors) // 3))
    first_goal = next((i + 1 for i, m in enumerate(history) if m.goal_events), None)
    statuses = [attempt["status"] for attempt in attempts]
    return {
        "cycles": len(history),
        "action_counts": actions,
        "selector_mode_counts": modes,
        "tied_score_cycles": sum(1 for m in history if getattr(m, "tie_resolved", False)),
        "rbta_non_continue": sum(1 for m in history if m.rbta_action != "CONTINUE"),
        "violations_total": sum(int(m.violations_count) for m in history),
        "violations_by_type": _violation_types(history),
        "cycles_on_goal": sum(1 for m in history if m.goal_reached),
        "goal_events": len(latencies),
        "first_goal_cycle": first_goal,
        "goal_latencies": list(latencies),
        "attempts": list(attempts),
        "attempts_total": len(statuses),
        "successes": statuses.count("success"),
        "timeouts": statuses.count("timeout"),
        "censored": statuses.count("censored"),
        "prediction_error_early": round(statistics.fmean(errors[:window]), 6) if errors else None,
        "prediction_error_late": round(statistics.fmean(errors[-window:]), 6) if errors else None,
        "prediction_error_missing": len(history) - len(errors),
        "prediction_error_missing_reasons": dict(sorted(
            (str(reason), sum(1 for m in history if getattr(m, "prediction_error_reason", None) == reason))
            for reason in {
                getattr(m, "prediction_error_reason", None) for m in history
                if getattr(m, "prediction_error_reason", None) is not None
            }
        )),
        "position_changes": sum(bool(getattr(m, "position_changed", False)) for m in history),
        "stationary_cycles": sum(not bool(getattr(m, "position_changed", False)) for m in history),
        "neutral_actions": sum(
            m.action_name == "STAY" or m.selector_mode in {"discrete_safe_mode", "emergency_stop"}
            for m in history
        ),
        "prediction_scored_decisions_before_first_arrival": sum(
            bool(getattr(m, "prediction_scored_before_first_arrival", False))
            for m in history
        ),
    }


def _timing(history: Sequence[Any]) -> Dict[str, Any]:
    latencies = sorted(float(m.latency_ms) for m in history)
    if not latencies:
        return {}
    p95 = latencies[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))]
    return {
        "mean_latency_ms": round(statistics.fmean(latencies), 3),
        "median_latency_ms": round(statistics.median(latencies), 3),
        "p95_latency_ms": round(p95, 3),
    }


def _environment() -> Dict[str, str]:
    import numpy

    from phca import __version__

    return {
        "phca": __version__,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
    }


def _bootstrap_mean_ci(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    if len(values) < 2:
        return None, None
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(values)
    means = sorted(
        statistics.fmean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(BOOTSTRAP_RESAMPLES)
    )
    low = means[int(0.025 * (BOOTSTRAP_RESAMPLES - 1))]
    high = means[int(0.975 * (BOOTSTRAP_RESAMPLES - 1))]
    return round(low, 4), round(high, 4)


def _emit(payload: Dict[str, Any], out: Optional[str]) -> None:
    if out:
        Path(out).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def _format_counts(counts: Dict[str, int]) -> str:
    return ", ".join(f"{key} {value}" for key, value in counts.items()) or "none"


def _print_run(result: Dict[str, Any]) -> None:
    cfg, s = result["config"], result["summary"]
    continuous = cfg.get("env") == "pendulum"
    if continuous:
        header = f"phca run  env=pendulum seed={cfg['seed']} cycles={cfg['cycles']}"
    else:
        header = (
            f"phca run  env={cfg['env']} size={cfg['size']} seed={cfg['seed']} "
            f"selector={cfg['selector']} cycles={cfg['cycles']}"
        )
        if cfg.get("partial_obs_radius") is not None:
            header += f" partial_obs_radius={cfg['partial_obs_radius']}"
    print(header)
    if continuous:
        print(f"  actions           {s['cycles']} continuous torques (no goal is defined)")
    else:
        print(f"  actions           {s['action_counts']}")
    policy = cfg.get("resource_policy", "real-time (legacy)")
    if policy == RESOURCE_POLICY:
        print(f"  resource policy   {policy}: {DISABLED_CHECKS} are not checked")
    else:
        print(f"  resource policy   {policy}")
    print(f"  selector modes    {s['selector_mode_counts']}")
    if "tied_score_cycles" in s and cfg.get("selector") == "learned":
        print(f"  tied scores       {s['tied_score_cycles']} cycles, "
              f"resolved by tie policy '{cfg.get('tie_policy', 'first')}'")
    if not continuous:
        print(
            f"  first goal        cycle {s['first_goal_cycle']}"
            if s["first_goal_cycle"]
            else "  first goal        not reached"
        )
    if "attempts" in s and not continuous:
        statuses = [attempt["status"] for attempt in s["attempts"]]
        print(f"  attempts          {len(statuses)} total: {statuses.count('success')} succeeded, "
              f"{statuses.count('timeout')} timed out, {statuses.count('censored')} incomplete")
    if s["goal_latencies"]:
        lat = s["goal_latencies"]
        print(f"  arrival           mean {statistics.fmean(lat):.1f} cycles among successes, "
              f"{lat[:8]}")
    early = s.get("prediction_error_early")
    late = s.get("prediction_error_late")
    error_text = (
        f"{early:.3f} -> {late:.3f} (early -> late)"
        if early is not None and late is not None else "unavailable"
    )
    print(f"  prediction error  {error_text}; missing {s.get('prediction_error_missing', 0)}")
    by_type = s.get("violations_by_type")
    detail = f" ({_format_counts(by_type)})" if by_type is not None else ""
    print(
        f"  resource checks   {s['rbta_non_continue']} cycles not CONTINUE, "
        f"{s['violations_total']} violations{detail}"
    )


def _print_bench(result: Dict[str, Any]) -> None:
    cfg = result["config"]
    policy = cfg.get("resource_policy", "real-time (legacy)")
    print(f"resource policy: {policy}")
    if "tie_policy" in cfg:
        print(f"tie policy: {cfg['tie_policy']}   model input: {cfg.get('model_input', 'normal')}"
              f"   learning: {cfg.get('learning', 'on')}"
              f"   partial_obs_radius: {cfg.get('partial_obs_radius')}")
    print(
        f"{'size':>4} {'seed':>4} {'selector':<9} {'goals':>5} "
        f"{'mean arrival':>12} {'first goal':>10} {'PE late':>8}"
    )
    for row in result["rows"]:
        mean = row["mean_goal_latency"]
        first = row["first_goal_cycle"]
        late_error = row["prediction_error_late"]
        print(
            f"{row['size']:>4} {row['seed']:>4} {row['selector']:<9} "
            f"{row['goal_events']:>5} "
            f"{(f'{mean:.1f}' if mean is not None else '-'):>12} "
            f"{(str(first) if first is not None else '-'):>10} "
            f"{(f'{late_error:.3f}' if late_error is not None else '-'):>8}"
        )
    print()
    for agg in result["aggregate"]:
        mean = agg["mean_goal_latency"]
        attempts = agg.get("attempts_total")
        total = f"/{attempts} attempts" if attempts is not None else " events (legacy)"
        line = (
            f"{agg['selector']:<9} size {agg['size']:>2}: successes {agg['goal_events']}{total}, "
            f"mean arrival among successes {(f'{mean:.2f}' if mean is not None else 'n/a')}"
        )
        paired = agg.get("paired_vs_geometry")
        if paired and paired.get("mean_success_difference") is not None:
            low, high = paired["ci95"]
            ci = f"[{low:+.2f}, {high:+.2f}]" if low is not None else "n/a"
            line += (f"; vs geometry {paired['mean_success_difference']:+.2f} "
                     f"successes/seed, 95% CI {ci}")
        print(line)


def _parse_int_list(raw: str, flag: str) -> List[int]:
    values: List[int] = []
    try:
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part[1:]:
                low_text, high_text = part.split("-", 1) if part[0] != "-" else (part, "")
                low, high = int(low_text), int(high_text)
                if high < low:
                    raise UsageError(f"{flag} range {part!r} is decreasing")
                if flag == "--seeds":
                    _validate_seeds((low, high))
                if len(values) + high - low + 1 > MAX_LIST_ENTRIES:
                    raise UsageError(f"{flag} permits at most {MAX_LIST_ENTRIES} entries")
                values.extend(range(low, high + 1))
            else:
                values.append(int(part))
                if len(values) > MAX_LIST_ENTRIES:
                    raise UsageError(f"{flag} permits at most {MAX_LIST_ENTRIES} entries")
    except ValueError as exc:
        raise UsageError(
            f"{flag} must be comma-separated integers or ranges like 0-29, got {raw!r}"
        ) from exc
    if not values:
        raise UsageError(f"{flag} is empty")
    if len(set(values)) != len(values):
        raise UsageError(f"{flag} contains duplicates")
    return values


def _parse_choice_list(raw: str, flag: str, allowed: Sequence[str]) -> List[str]:
    values = [part.strip() for part in raw.split(",") if part.strip()]
    if not values:
        raise UsageError(f"{flag} is empty")
    unknown = [value for value in values if value not in allowed]
    if unknown:
        raise UsageError(f"{flag} entries must be among {tuple(allowed)}, got {unknown}")
    if len(set(values)) != len(values):
        raise UsageError(f"{flag} contains duplicates")
    return values


def _validate_common(args: argparse.Namespace) -> None:
    if args.cycles < 1:
        raise UsageError("--cycles must be at least 1")
    if args.relocate_goal_every is not None and args.relocate_goal_every < 0:
        raise UsageError("--relocate-goal-every must be >= 0")
    radius = getattr(args, "partial_obs_radius", None)
    if radius is not None and radius < 1:
        raise UsageError("--partial-obs-radius must be at least 1")


def _validate_seeds(seeds: Sequence[int]) -> None:
    if any(seed < 0 or seed > MAX_SEED for seed in seeds):
        raise UsageError(f"seeds must be between 0 and {MAX_SEED}")


def _grid_defaults(args: argparse.Namespace) -> None:
    for name, default in (("size", 5), ("selector", "geometry"),
                          ("tie_policy", "defer"), ("model_input", "normal"),
                          ("relocate_goal_every", 0)):
        if getattr(args, name, None) is None:
            setattr(args, name, default)


def cmd_run(args: argparse.Namespace) -> int:
    _validate_common(args)
    _validate_seeds([args.seed])
    if args.env == "pendulum":
        grid_options = ("size", "selector", "tie_policy", "model_input",
                        "partial_obs_radius", "relocate_goal_every", "frontier_fallback")
        explicit_grid_option = any(
            getattr(args, option) is not None
            if option != "frontier_fallback"
            else bool(getattr(args, option))
            for option in grid_options
        )
        if explicit_grid_option:
            raise UsageError(
                "--size, --selector, --tie-policy, --model-input, --partial-obs-radius, "
                "--relocate-goal-every and --frontier-fallback apply to --env grid only"
            )
    _grid_defaults(args)
    _, history, latencies, attempts = _run_cycles(
        args.env, args.size, args.seed, args.selector,
        args.cycles, args.relocate_goal_every,
        args.tie_policy, args.model_input, args.partial_obs_radius, args.learning,
        args.frontier_fallback,
    )
    if args.env == "pendulum":
        config: Dict[str, Any] = {
            "env": "pendulum",
            "seed": args.seed,
            "selector": "continuous_mpc",
            "resource_policy": RESOURCE_POLICY,
            "cycles": args.cycles,
            "learning": args.learning,
        }
    else:
        config = {
            "env": args.env,
            "size": args.size,
            "seed": args.seed,
            "selector": args.selector,
            "goal_policy": "fixed_extrinsic",
            "tie_policy": args.tie_policy,
            "model_input": args.model_input,
            "learning": args.learning,
            "partial_obs_radius": args.partial_obs_radius,
            "resource_policy": RESOURCE_POLICY,
            "cycles": args.cycles,
            "relocate_goal_every": args.relocate_goal_every,
            "frontier_fallback": bool(args.frontier_fallback),
        }
    result = {
        "schema": SCHEMA,
        "command": "run",
        "config": config,
        "environment": _environment(),
        "summary": _summarize(history, latencies, attempts),
        "timing": _timing(history),
    }
    _emit(result, args.out)
    if not args.quiet:
        _print_run(result)
    return EXIT_OK


def cmd_bench(args: argparse.Namespace) -> int:
    _validate_common(args)
    _grid_defaults(args)
    sizes = _parse_int_list(args.sizes, "--sizes")
    for size in sizes:
        if size not in GRID_SIZES:
            raise UsageError(f"--sizes entries must be one of {GRID_SIZES}, got {size}")
    seeds = _parse_int_list(args.seeds, "--seeds")
    _validate_seeds(seeds)
    selectors = _parse_choice_list(args.selectors, "--selectors", SELECTORS)

    rows = []
    for size in sizes:
        for seed in seeds:
            for selector in selectors:
                _, history, latencies, attempts = _run_cycles(
                    "grid", size, seed, selector, args.cycles,
                    args.relocate_goal_every, args.tie_policy, args.model_input,
                    args.partial_obs_radius, args.learning, args.frontier_fallback,
                )
                summary = _summarize(history, latencies, attempts)
                rows.append({
                    "size": size,
                    "seed": seed,
                    "selector": selector,
                    "cycles": summary["cycles"],
                    "goal_events": len(latencies),
                    "attempts_total": summary["attempts_total"],
                    "successes": summary["successes"],
                    "timeouts": summary["timeouts"],
                    "censored": summary["censored"],
                    "attempt_goals": [attempt["goal"] for attempt in attempts],
                    "attempts": attempts,
                    "goal_latencies": list(latencies),
                    "mean_goal_latency": (
                        round(statistics.fmean(latencies), 3) if latencies else None
                    ),
                    "first_goal_cycle": summary["first_goal_cycle"],
                    "prediction_error_early": summary["prediction_error_early"],
                    "prediction_error_late": summary["prediction_error_late"],
                    "selector_mode_counts": summary["selector_mode_counts"],
                    "tied_score_cycles": summary["tied_score_cycles"],
                    "violations_total": summary["violations_total"],
                    "violations_by_type": summary["violations_by_type"],
                    "prediction_error_missing": summary["prediction_error_missing"],
                    "prediction_error_missing_reasons": summary["prediction_error_missing_reasons"],
                    "position_changes": summary["position_changes"],
                    "stationary_cycles": summary["stationary_cycles"],
                    "neutral_actions": summary["neutral_actions"],
                    "prediction_scored_decisions_before_first_arrival": (
                        summary["prediction_scored_decisions_before_first_arrival"]
                    ),
                })

    aggregate = []
    for size in sizes:
        geometry_by_seed = {
            row["seed"]: row["successes"]
            for row in rows if row["size"] == size and row["selector"] == "geometry"
        }
        for selector in selectors:
            group = [row for row in rows if row["size"] == size and row["selector"] == selector]
            pooled = [lat for row in group for lat in row["goal_latencies"]]
            entry: Dict[str, Any] = {
                "size": size,
                "selector": selector,
                "seeds": len(group),
                "goal_events": sum(row["goal_events"] for row in group),
                "attempts_total": sum(row["attempts_total"] for row in group),
                "timeouts": sum(row["timeouts"] for row in group),
                "censored": sum(row["censored"] for row in group),
                "seeds_without_success": sum(1 for row in group if row["successes"] == 0),
                "mean_goal_latency": round(statistics.fmean(pooled), 3) if pooled else None,
                "violations_by_type": _violation_types_from_rows(group),
            }
            if geometry_by_seed and selector != "geometry":
                differences = [
                    row["successes"] - geometry_by_seed[row["seed"]] for row in group
                ]
                low, high = _bootstrap_mean_ci(differences)
                entry["paired_vs_geometry"] = {
                    "mean_success_difference": round(statistics.fmean(differences), 4),
                    "ci95": [low, high],
                    "method": f"seed-level bootstrap, {BOOTSTRAP_RESAMPLES} resamples",
                }
            aggregate.append(entry)

    result = {
        "schema": SCHEMA,
        "command": "bench",
        "config": {
            "env": "grid",
            "goal_policy": "fixed_extrinsic",
            "resource_policy": RESOURCE_POLICY,
            "sizes": sizes,
            "seeds": seeds,
            "selectors": selectors,
            "tie_policy": args.tie_policy,
            "model_input": args.model_input,
            "learning": args.learning,
            "partial_obs_radius": args.partial_obs_radius,
            "cycles": args.cycles,
            "relocate_goal_every": args.relocate_goal_every,
            "frontier_fallback": bool(args.frontier_fallback),
        },
        "environment": _environment(),
        "rows": rows,
        "aggregate": aggregate,
    }
    _emit(result, args.out)
    if not args.quiet:
        _print_bench(result)
    return EXIT_OK


def _violation_types_from_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        for kind, count in row.get("violations_by_type", {}).items():
            counts[kind] = counts.get(kind, 0) + int(count)
    return dict(sorted(counts.items()))


def cmd_replay(args: argparse.Namespace) -> int:
    path = Path(args.session)
    if not path.is_file():
        raise UsageError(f"session file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise UsageError(f"session file is not valid json: {exc}") from exc
    if not isinstance(payload, dict):
        raise UsageError("session must be a JSON object")
    if payload.get("schema") not in ACCEPTED_SCHEMAS:
        raise UsageError(
            f"unexpected schema {payload.get('schema')!r}; expected one of {ACCEPTED_SCHEMAS}"
        )

    def validate_finite(value: Any) -> None:
        if isinstance(value, float) and not math.isfinite(value):
            raise UsageError("session contains a non-finite number")
        if isinstance(value, dict):
            for item in value.values():
                validate_finite(item)
        elif isinstance(value, list):
            for item in value:
                validate_finite(item)

    validate_finite(payload)
    command = payload.get("command")
    if command not in ("run", "bench"):
        raise UsageError(f"cannot replay a result of command {command!r}")
    if not isinstance(payload.get("config"), dict):
        raise UsageError("session config must be an object")
    if command == "run" and not isinstance(payload.get("summary"), dict):
        raise UsageError("run session summary must be an object")
    if command == "bench" and not all(isinstance(payload.get(key), list)
                                       for key in ("rows", "aggregate")):
        raise UsageError("bench session rows and aggregate must be arrays")
    rendered = io.StringIO()
    try:
        with contextlib.redirect_stdout(rendered):
            if command == "run":
                _print_run(payload)
            else:
                _print_bench(payload)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        raise UsageError(f"invalid {command} session: {exc}") from exc
    schema = payload["schema"]
    legacy = ", legacy goal-event semantics" if schema == "phca.result.v1" else ""
    print(f"session   {path}  ({command}, {schema}{legacy}; stored result, not re-executed)")
    environment = payload.get("environment")
    if isinstance(environment, dict):
        print("recorded  " + ", ".join(f"{k} {v}" for k, v in sorted(environment.items())))
    print(rendered.getvalue(), end="")
    return EXIT_OK


def _add_grid_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tie-policy", default=None, choices=TIE_POLICIES,
                        help="how the learned selector resolves equal scores "
                             "(defer: use the planner; random: seeded; first: historical)")
    parser.add_argument("--model-input", default=None, choices=MODEL_INPUTS,
                        help="scrambled permutes candidate predictions before scoring (null control)")
    parser.add_argument("--partial-obs-radius", type=int, default=None,
                        help="reveal nearby walls in a square and the goal by Manhattan distance")
    parser.add_argument("--frontier-fallback", action="store_true",
                        help="opt in to geometric frontier fallback for learned RBTA-limited cycles")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phca",
        description="Run the PHCA cognitive cycle, compare selectors, or re-print a result.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one agent for N cycles")
    run.add_argument("--env", default="grid", choices=("grid", "pendulum"))
    run.add_argument("--size", type=int, default=None, choices=GRID_SIZES,
                     help="grid edge length (grid env only)")
    run.add_argument("--cycles", type=int, default=100)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--selector", default=None, choices=SELECTORS,
                     help="geometry: planner (default); learned: prediction-scored; "
                          "random: uniform control (grid env only)")
    run.add_argument("--relocate-goal-every", type=int, default=None,
                     help="move the goal every N cycles (0 = off)")
    run.add_argument("--learning", choices=LEARNING_MODES, default="on",
                     help="enable or freeze predictor weight updates")
    _add_grid_options(run)
    run.add_argument("--out", default=None, help="write the result JSON here")
    run.add_argument("--quiet", action="store_true", help="suppress the human summary")
    run.set_defaults(func=cmd_run)

    bench = sub.add_parser("bench", help="compare selectors across sizes and seeds")
    bench.add_argument("--sizes", default="5,10", help="comma-separated grid sizes")
    bench.add_argument("--seeds", default="0,1,2",
                       help="comma-separated seeds or ranges, e.g. 0-29")
    bench.add_argument("--selectors", default="geometry,learned",
                       help=f"comma-separated subset of {','.join(SELECTORS)}")
    bench.add_argument("--cycles", type=int, default=200)
    bench.add_argument("--relocate-goal-every", type=int, default=25,
                       help="move the goal every N cycles (0 = off)")
    bench.add_argument("--learning", choices=LEARNING_MODES, default="on",
                       help="enable or freeze predictor weight updates")
    _add_grid_options(bench)
    bench.add_argument("--out", default=None, help="write the result JSON here")
    bench.add_argument("--quiet", action="store_true", help="suppress the table")
    bench.set_defaults(func=cmd_bench)

    replay = sub.add_parser(
        "replay", help="re-print a stored run or bench result (does not re-execute)",
    )
    replay.add_argument("--session", required=True, help="path to a result JSON")
    replay.set_defaults(func=cmd_replay)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except MissingDependency as exc:
        print(f"phca: {exc}", file=sys.stderr)
        return EXIT_DEPENDENCY
    except UsageError as exc:
        print(f"phca: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:  # pragma: no cover - unexpected failure path
        print(f"phca: unexpected failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
