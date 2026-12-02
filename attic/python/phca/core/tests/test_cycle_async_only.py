"""Tests that only exercised the archived asynchronous cycle.

Archived from ``python/phca/core/tests/test_cycle.py``. Removed together with the async threads in the same change.

Inert: not collected by pytest and not importable from the package.
"""

# flake8: noqa
# fmt: off


    def test_async_queue_miss_does_not_create_synthetic_cycle(self):
        cycle = CognitiveCycle.build_for_env(size=5, seed=42, use_mlp=True)
        worker = threading.Thread(target=cycle._learning_loop)
        worker.start()
        time.sleep(0.15)
        cycle._stop_event.set()
        worker.join(timeout=1.0)

        assert not worker.is_alive()
        assert cycle.cycle_count == 0
        assert cycle.metrics_history == []

    def test_async_run_completes_exact_requested_cycle_count(self):
        cycle = CognitiveCycle.build_for_env(size=5, seed=42, use_mlp=True)
        cycle._async_mode = True

        result = cycle.run(5)

        assert result["total_cycles"] == 5
        assert cycle.cycle_count == 5
        assert cycle._action_thread is not None
        assert not cycle._action_thread.is_alive()
        assert cycle._learning_thread is not None
        assert not cycle._learning_thread.is_alive()
