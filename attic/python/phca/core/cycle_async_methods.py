"""Experimental asynchronous action/learning threads.

Archived from ``python/phca/core/cycle.py`` (class ``CognitiveCycle``).
Removed because no entry point enabled it; only one test set _async_mode directly.

This file is inert: it is not importable as part of the package,
is excluded from tests and lint, and is kept for reference only.
"""

# flake8: noqa
# fmt: off


class _ArchivedCognitiveCycleMethods:
    def start_async(self) -> None:
        """Start the async action and learning threads.

        In async mode, Thread A continuously runs the perception-action
        cycle and pushes ``ActionResult`` to a queue.  Thread B pulls
        results and runs the learning phase (PEU, TSPL, G'.learn, M3)
        with RBTA enforcement, logging, and consolidation.

        This is safe to call multiple times — subsequent calls are no-ops
        when threads are already running.
        """
        if self._action_thread is not None and self._action_thread.is_alive():
            return
        self._async_mode = True
        self._stop_event.clear()
        self._action_thread = threading.Thread(
            target=self._action_loop, name="phca-action", daemon=True,
        )
        self._learning_thread = threading.Thread(
            target=self._learning_loop, name="phca-learning", daemon=True,
        )
        self._action_thread.start()
        self._learning_thread.start()
        _log(logger, "info", "cycle.async.start")


    def stop_async(self, timeout: float = 5.0) -> None:
        """Signal stop and join both threads."""
        self._stop_event.set()
        self._learning_done_event.set()
        if self._action_thread is not None and self._action_thread.is_alive():
            self._action_thread.join(timeout=timeout)
        if self._learning_thread is not None and self._learning_thread.is_alive():
            self._learning_thread.join(timeout=timeout)
        self._async_mode = False
        _log(logger, "info", "cycle.async.stop")


    def _action_loop(self) -> None:
        """Thread A: continuous perception-action loop (experimental).

        Each iteration:
          1. Apply RBTA carry from prior learning-thread cycle (parity with sync)
          2. Run perception cycle (ASI → M2 → prediction → regulation)
          3. Select and execute action
          4. Push ActionResult to ``_action_result_queue``
          5. If terminal, reset environment

        Note: async mode remains experimental; calibration probes are sync-only.
        """
        while not self._stop_event.is_set():
            try:
                if (
                    self._async_cycle_target is not None
                    and self.cycle_count >= self._async_cycle_target
                ):
                    break
                # Reset RBTA flags then apply carry (same as sync step())
                self._rbta_skip_feedback = False
                self._rbta_skip_consolidation = False
                self._rbta_action_candidate_limit = None
                if self._rbta_carry_action == EnforcerAction.TERMINATE:
                    self._rbta_skip_feedback = True
                elif self._rbta_carry_action == EnforcerAction.INTERRUPT:
                    self._rbta_action_candidate_limit = 1

                # Phase A/B model access is serialized with learning. The
                # environment step remains outside the lock.
                perception_metrics = CycleMetrics(cycle_id=self.cycle_count)
                with self._model_lock:
                    self._run_perception_cycle(perception_metrics)
                    if self._rbta_skip_feedback or self._asi_stale_safe_mode:
                        action = self._neutral_action()
                    else:
                        action = self._select_action()
                    state_before = copy.deepcopy(self.current_state)
                    prediction_before = copy.deepcopy(self.last_prediction)
                    attention_weights = self._attention_weights.copy()
                    action_rationale = copy.deepcopy(self.last_action_rationale)
                    goal_drive_id = (
                        self.current_goal.drive_id if self.current_goal else None
                    )
                    prediction_confidence = perception_metrics.prediction_confidence
                    skip_feedback = self._rbta_skip_feedback

                if self._is_continuous:
                    obs, step_reward, terminal, info = self.env.step(
                        np.asarray(action, dtype=np.float32)
                    )
                else:
                    obs, step_reward, terminal, info = self.env.step(action)
                self._last_step_reward = float(step_reward)

                # Push result to learning thread (age unused — queue emptiness is the miss signal)
                result = ActionResult(
                    reward=step_reward,
                    terminal=terminal,
                    state=obs,
                    age=0,
                    action=action,
                    info=info,
                    state_before=state_before,
                    prediction=prediction_before,
                    prediction_confidence=prediction_confidence,
                    attention_weights=attention_weights,
                    action_rationale=action_rationale,
                    module_timings=dict(perception_metrics.module_timings),
                    goal_drive_id=goal_drive_id,
                    skip_feedback=skip_feedback,
                )
                self._learning_done_event.clear()
                self._action_result_queue.put(result)
                while not self._learning_done_event.wait(timeout=0.1):
                    if self._stop_event.is_set():
                        break

                if terminal:
                    self.env.reset()
                    with self._model_lock:
                        self.gprime.reset()
                        self.sanitizer.reset()
                        self._grounding_adapter.reset()
                        self._last_goal_pos = None
                        self._goal_switch_cooldown = 0
                    self._episode_index += 1
                    self._at_goal_dwell = 0

            except Exception as e:
                _log(logger, "error", "cycle.action_loop.error", error=str(e))
                if self._stop_event.wait(timeout=0.1):
                    break


    def _learning_loop(self) -> None:
        """Thread B: continuous learning loop.

        Each iteration:
          1. Pull an ActionResult from the queue (blocking with timeout)
          2. If queue miss (None), skip learning (inert age-staleness removed)
          3. Run the learning phase (PEU + TSPL + G'.learn + M3)
          4. RBTA enforcement + resilience + logging + consolidation
        """
        while not self._stop_event.is_set():
            result: ActionResult | None = None
            result_completed = False
            try:
                # Block for up to STALE_THRESHOLD_MS for a result
                try:
                    result = self._action_result_queue.get(
                        timeout=STALE_THRESHOLD_MS / 1000.0
                    )
                except queue.Empty:
                    pass

                t_start = time.perf_counter()
                metrics = CycleMetrics(cycle_id=self.cycle_count)

                # ── Learning efficiency tracking (Scenario 1) ─────────
                if result is None:
                    self._cache_miss += 1
                else:
                    self._cache_hit += 1
                total = self._cache_hit + self._cache_miss
                if total > 0 and (total - self._last_efficiency_log_cycle) >= 1000:
                    rate = self._cache_hit / total * 100.0
                    new_hits = self._cache_hit - self._last_hits_at_log
                    _log(logger, "info", "cycle.learning_efficiency",
                         hits=self._cache_hit, misses=self._cache_miss,
                         rate=f"{rate:.1f}%",
                         window_hits=new_hits)
                    self._last_efficiency_log_cycle = total
                    self._last_hits_at_log = self._cache_hit
                    if new_hits == 0:
                        self._zero_hit_windows += 1
                    else:
                        self._zero_hit_windows = 0
                    if self._zero_hit_windows >= 10:
                        _log(logger, "warning", "cycle.learning_starvation",
                             consecutive_zero_windows=self._zero_hit_windows,
                             action="triggering_fallback_controller")
                        self._fallback_controller.notify_failure(
                            "learning_starvation", severity=0.7, cycle=self.cycle_count,
                        )

                # Queue misses are telemetry only, not synthetic cognitive cycles.
                if result is None:
                    continue

                # Phase C: Learning
                action_vec_step = (
                    np.asarray(result.action, dtype=np.float32)
                    if isinstance(result.action, (list, np.ndarray))
                    else None
                )
                metrics.prediction_confidence = result.prediction_confidence
                metrics.module_timings.update(result.module_timings or {})
                with self._model_lock:
                    self._run_learning_phase(
                        metrics,
                        result.action,
                        result.state,
                        result.info or {"goal_reached": False},
                        action_vec_step,
                        state_before=result.state_before,
                        prediction_before=result.prediction,
                        attention_weights=result.attention_weights,
                        action_rationale=result.action_rationale,
                        goal_drive_id=result.goal_drive_id,
                        skip_feedback=result.skip_feedback,
                    )

                    metrics.latency_ms = (time.perf_counter() - t_start) * 1000
                    metrics.staleness_ratio = (
                        self._staleness_trigger_count / max(self.cycle_count, 1)
                    )
                    self._finalize_learning_cycle(metrics, result)
                self._action_result_queue.task_done()
                result_completed = True
                self._learning_done_event.set()

                if result.terminal:
                    _log(logger, "info", "cycle.async.terminal",
                         cycle=self.cycle_count,
                         reward=f"{result.reward:.3f}")

            except Exception as e:
                if result is not None and not result_completed:
                    self._action_result_queue.task_done()
                self._learning_done_event.set()
                _log(logger, "error", "cycle.learning_loop.error",
                     cycle=self.cycle_count, error=str(e))
                if self._stop_event.wait(timeout=0.1):
                    break


    def _finalize_learning_cycle(
        self,
        metrics: CycleMetrics,
        result: ActionResult | None,
    ) -> None:
        """RBTA enforcement, resilience, logging, consolidation, cycle count.

        Shared by ``_learning_loop`` and (eventually) ``step()``.
        """
        # RBTA enforcement
        self._collect_runtime_log(metrics)
        self.runtime_log["CYCLE"] = metrics.latency_ms / 1000.0
        hpm_spec = self._build_hpm_spec()
        hpm_bounds = self.hpm_validator.compute_bounds(hpm_spec, self.runtime_log)
        reg_b_time, reg_b_energy = self._scaled_hpm_composite_bounds(hpm_bounds)
        composition_tree = self._build_full_composition_tree(reg_b_time, reg_b_energy)
        violations, enforcer_action = self.rbta.check_cycle(
            runtime_log=self.runtime_log,
            memory_log=self.memory_log,
            energy_log=self.energy_log,
            belief_entropies=self.belief_entropies,
            sensor_failure_count=self.sensor_failure_count,
            asi_failure_limit=self.asi_failure_limit,
            composition_tree=composition_tree,
            warmup=(self.cycle_count == 0),
        )
        metrics.rbta_action = enforcer_action.name
        metrics.violations_count = len(violations)
        metrics.violations_by_type = {}
        for v in violations:
            metrics.violations_by_type[v.bound_type] = metrics.violations_by_type.get(v.bound_type, 0) + 1
        self.last_violations = violations
        self._rbta_carry_action = enforcer_action
        if enforcer_action in (EnforcerAction.INTERRUPT, EnforcerAction.TERMINATE):
            self._rbta_skip_consolidation = True

        # Cognitive resilience
        snapshot = self._build_resilience_snapshot(metrics)
        events = self._resilience_detector.detect(snapshot)
        if events:
            self._resilience_recovery.apply(self, events)
            for e in events:
                self._fallback_controller.notify_failure(
                    e.mode_id, e.severity, self.cycle_count,
                )
        prior_events = list(metrics.failure_events)
        metrics.failure_events = prior_events + [e.mode_id for e in events]
        metrics.recovery_active = self._resilience_recovery.any_active()
        metrics.emergency_active = self._fallback_controller.active()
        metrics.emergency_entropy = self._fallback_controller.smoothed_entropy

        # Consolidation
        if self._rbta_skip_consolidation or not self.interventions.enable_consolidation:
            metrics.module_timings["consolidation"] = 0.0
        else:
            t_consol = time.perf_counter()
            consol_report = self.consolidation.step(
                self.cycle_count,
                gprime=self.gprime if self.interventions.enable_gprime_learn else None,
            )
            metrics.module_timings["consolidation"] = (
                time.perf_counter() - t_consol
            ) * 1000
            if consol_report.success and consol_report.episodes_processed > 0:
                recent_facts = self.consolidation.get_semantic_facts(
                    min_confidence=0.3, max_results=10,
                )
                fact_types = {}
                for f in recent_facts:
                    fact_types[f.fact_type] = fact_types.get(f.fact_type, 0) + 1
                _log(logger, "info", "cycle.consolidation",
                     episodes=consol_report.episodes_processed,
                     facts=consol_report.facts_generated,
                     fact_types=fact_types,
                     total_facts=self.consolidation.get_stats()["total_facts_stored"],
                     ms=f"{consol_report.duration_ms:.1f}")
        self.runtime_log["CONSOL"] = metrics.module_timings.get("consolidation", 0.0) / 1000.0
        consol_energy = max(0.1, min(10.0, self.runtime_log["CONSOL"] * 50.0))
        self.energy_log["CONSOL"] = consol_energy

        # Publish completed async cycles after consolidation as well. The worker
        # already measured latency before entering this method, so add the final
        # consolidation duration rather than exposing a pre-consolidation frame.
        metrics.latency_ms += float(metrics.module_timings.get("consolidation", 0.0) or 0.0)
        self._collect_runtime_log(metrics)
        self.runtime_log["CYCLE"] = metrics.latency_ms / 1000.0
        consol_stats = self.consolidation.get_stats()
        metrics.drive_id = self.current_goal.drive_id if self.current_goal else 1
        metrics.skill_accuracy = self.tspl.skill_accuracy
        metrics.skill_compiled = self.tspl.skill_compiled
        metrics.fact_count = consol_stats.get("total_facts_stored", 0)
        metrics.m3_count = (
            self.consolidation.m3.count() if hasattr(self, "consolidation") else 0
        )
        metrics.episode_count = int(self._episode_index)
        metrics.task_id = self._current_task_id
        if metrics.fact_count == self._last_fact_count:
            self._fact_stagnant_cycles += 1
        else:
            self._fact_stagnant_cycles = 0
        self._last_fact_count = metrics.fact_count
        self.metrics_history.append(metrics)
        for observer in self.observers:
            observer.on_cycle(self, metrics)
        if self.trace_collector is not None:
            self.trace_collector.record(
                cycle_id=self.cycle_count,
                action=metrics.action_taken,
                reward=self._last_step_reward,
                prediction_error=metrics.prediction_error,
                prediction_confidence=metrics.prediction_confidence,
                goal_drive=metrics.drive_id,
                rbta_action=metrics.rbta_action,
                violations=metrics.violations_count,
                latency_ms=metrics.latency_ms,
                goal_reached=metrics.goal_reached,
                module_timings=dict(metrics.module_timings),
                attention_weights=(
                    self._attention_weights.tolist()
                    if self.interventions.enable_attention else None
                ),
                env_goal_relocated=self._env_goal_relocated,
                action_rationale=self.last_action_rationale,
                candidate_scores=self.last_candidate_scores,
            )
            self._env_goal_relocated = False
        if len(self.metrics_history) > 5000:
            self.metrics_history = self.metrics_history[-5000:]

        # Increment cycle counter + anneal PER beta
        self.cycle_count += 1
        self._anneal_per_beta()
