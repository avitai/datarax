"""P5: Checkpoint speed target tests.

Target: a datarax checkpoint cycle within 1.5x of raw Orbax on PR-1.

``IteratorCheckpoint`` wraps substrax's ``OrbaxCheckpointStore``, which uses
Orbax V1's ``training.Checkpointer`` writing native PyTree checkpointables
alongside ``JsonHandler`` metadata records. The comparative benchmark measures
what datarax's layer adds on top of that same V1 checkpointer doing the same
save and restore cycle: state extraction, identity validation, and
``set_state``.
"""

import logging
from typing import Any

import jax.numpy as jnp
import pytest
from orbax.checkpoint import v1 as ocp

from datarax.checkpoint import IteratorCheckpoint
from tests.benchmarks.performance_targets import measure_latency


logger = logging.getLogger(__name__)


def _make_v1_checkpointer(directory: Any, *, max_to_keep: int) -> ocp.training.Checkpointer:
    """Open an Orbax V1 Checkpointer matching substrax's backend configuration."""
    context = ocp.Context()
    registry = ocp.handlers.local_registry(include_global_registry=True)
    registry.add(ocp.handlers.JsonHandler, checkpointable_name="metadata")
    context.checkpointables.registry = registry
    # Orbax 0.12.13's built-in policy classes type their callback argument as
    # PolicyCheckpointInfo while Checkpointer's protocol names CheckpointMetadata.
    return ocp.training.Checkpointer(
        str(directory),
        context=context,
        save_decision_policy=ocp.training.save_decision_policies.FixedIntervalPolicy(1),  # type: ignore[arg-type]
        preservation_policy=ocp.training.preservation_policies.LatestN(n=max_to_keep),  # type: ignore[arg-type]
    )


class _DictState:
    """A Checkpointable over a fixed state dictionary."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state

    def get_state(self) -> dict[str, Any]:
        return self.state

    def set_state(self, state: dict[str, Any]) -> None:
        self.state = state


@pytest.fixture
def model_state():
    """Representative model state (~4MB) used across P5 tests."""
    return {
        "params": {
            "dense": {"kernel": jnp.ones((1024, 1024)), "bias": jnp.zeros(1024)},
        },
        "batch_norm": {"mean": jnp.zeros(1024), "var": jnp.ones(1024)},
    }


@pytest.mark.benchmark
class TestP5CheckpointSpeed:
    """P5: Checkpoint save+restore within 1.5x of raw Orbax."""

    def test_save_restore_cycle(self, tmp_path):
        """Verify basic save/restore cycle works correctly."""
        state = {"params": {"kernel": jnp.ones((64, 64)), "bias": jnp.zeros(64)}}
        target = _DictState({"params": {"kernel": jnp.zeros((64, 64)), "bias": jnp.ones(64)}})

        with IteratorCheckpoint(tmp_path) as checkpoint:
            checkpoint.save(_DictState(state), step=0)
            checkpoint.restore(target, step=0)

        assert jnp.array_equal(target.state["params"]["kernel"], state["params"]["kernel"])
        assert jnp.array_equal(target.state["params"]["bias"], state["params"]["bias"])

    def test_save_latency_is_reasonable(self, tmp_path, model_state):
        """Verify checkpoint save latency is under 5 seconds for a 4MB state."""
        with IteratorCheckpoint(tmp_path, max_to_keep=10) as checkpoint:
            counter = [0]

            def save_cycle():
                counter[0] += 1
                checkpoint.save(_DictState(model_state), step=counter[0])

            latency = measure_latency(save_cycle, repetitions=3)
        logger.info(f"P5 save latency {latency * 1000:.1f}ms for a 4MB state, target 5s")
        assert latency < 5.0, f"Save latency {latency:.2f}s exceeds 5s target"

    def test_checkpoint_cycle_within_1_5x_orbax(self, tmp_path, model_state):
        """Compare the datarax checkpoint cycle against the Orbax V1 checkpointer it wraps.

        The two cycles alternate, so disk-cache and thread-pool drift over the
        run lands on both sides alike; the median paired ratio is the guard.
        This is the core P5 target-encoding test.
        """
        checkpointer = _make_v1_checkpointer(tmp_path / "orbax", max_to_keep=20)
        counter = [0]
        target = _DictState(model_state)

        with IteratorCheckpoint(tmp_path / "datarax", max_to_keep=20) as checkpoint:

            def datarax_cycle():
                checkpoint.save(_DictState(model_state), step=counter[0])
                checkpoint.restore(target, step=counter[0])

            def orbax_cycle():
                response = checkpointer.save_checkpointables_async(
                    counter[0],
                    {"data_iterator": model_state, "metadata": {"step": counter[0]}},
                    force=True,
                    overwrite=False,
                )
                assert response is not None
                response.result()
                checkpointer.wait()
                checkpointer.load_checkpointables(
                    counter[0],
                    abstract_checkpointables={"data_iterator": None, "metadata": None},
                )

            datarax_latencies: list[float] = []
            orbax_latencies: list[float] = []
            for _ in range(9):
                counter[0] += 1
                datarax_latencies.append(measure_latency(datarax_cycle, repetitions=1))
                orbax_latencies.append(measure_latency(orbax_cycle, repetitions=1))
        checkpointer.close()

        # The first two rounds absorb first-call filesystem and Orbax init costs. Each
        # remaining round yields one paired ratio, so a slow patch of disk hits both
        # sides of that pair; the median pair is the guard.
        ratios = sorted(
            datarax / orbax
            for datarax, orbax in zip(datarax_latencies[2:], orbax_latencies[2:], strict=True)
            if orbax > 0
        )
        ratio = ratios[len(ratios) // 2]
        measured = (
            f"Datarax checkpoint cycle is {ratio:.2f}x the Orbax V1 checkpointer's over "
            f"{len(ratios)} paired rounds (pair ratios {', '.join(f'{r:.2f}' for r in ratios)}; "
            f"datarax min {min(datarax_latencies) * 1000:.1f}ms, "
            f"orbax min {min(orbax_latencies) * 1000:.1f}ms)"
        )
        logger.info(f"P5 {measured}, target 1.5x")
        assert ratio <= 1.5, f"{measured}, exceeds 1.5x target"
