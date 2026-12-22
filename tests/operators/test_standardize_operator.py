"""Tests for reversible StandardizeOperator with scale-relative variance validation."""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.compiles import expect_compiles

from datarax.core import batch_ops
from datarax.core.element_batch import Batch, Element
from datarax.core.maybe import Maybe
from datarax.operators import StandardizeOperator, StandardizeOperatorConfig


def _make_batch(values: jax.Array, extra: jax.Array | None = None) -> Batch:
    data: dict[str, jax.Array] = {"x": values}
    if extra is not None:
        data["label"] = extra
    return batch_ops.from_arrays(data)


def _mixed_condition_standardize(
    x: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute float64 reference and Gohberg-Koltracht mixed kappa for (x - mean) / std."""
    x64 = np.asarray(x, dtype=np.float64)
    mean64 = np.asarray(mean, dtype=np.float64)
    std64 = np.asarray(std, dtype=np.float64)
    ref = (x64 - mean64) / std64
    # Exact elementwise sensitivities |df/dx|*|x| + |df/dmean|*|mean| + |df/dstd|*|std|
    # = (|x| + |mean| + |x - mean|) / |std|.
    sens = (np.abs(x64) + np.abs(mean64) + np.abs(x64 - mean64)) / np.abs(std64)
    kappa = float(np.linalg.norm(sens.ravel()) / max(float(np.linalg.norm(ref.ravel())), 1e-300))
    return ref, max(kappa, 1.0)


def _mixed_condition_round_trip(x: np.ndarray, mean: np.ndarray) -> float:
    """Gohberg-Koltracht mixed kappa for f(x, mu, s) = ((x - mu) / s) * s + mu.

    With independent input perturbations to x, mu, and s on the forward and
    inverse steps, |df/dx|*|x| + |df/dmu_fwd|*|mu| + |df/dmu_inv|*|mu| +
    |df/ds_fwd|*|s| + |df/ds_inv|*|s| = |x| + 2|mu| + 2|x - mu|.
    """
    x64 = np.asarray(x, dtype=np.float64)
    mean64 = np.asarray(mean, dtype=np.float64)
    sens = np.abs(x64) + 2.0 * np.abs(mean64) + 2.0 * np.abs(x64 - mean64)
    return max(float(np.linalg.norm(sens.ravel()) / np.linalg.norm(x64.ravel())), 1.0)


class TestStandardizeOperatorValidation:
    """Configuration, constant-feature policy, and fit-dtype validation checks."""

    def test_rejects_stochastic_config(self) -> None:
        with pytest.raises(ValueError, match="deterministic"):
            StandardizeOperatorConfig(stochastic=True, stream_name="augment")

    def test_rejects_invalid_constant_features_policy(self) -> None:
        data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        with pytest.raises(ValueError, match="constant_features"):
            StandardizeOperator.from_data(data, constant_features="epsilon")  # type: ignore[arg-type]

    def test_rejects_mutually_exclusive_field_key_and_subtree(self) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):
            StandardizeOperatorConfig(field_key="x", subtree={"x": None})

    def test_constant_features_unit_scale_substitutes_one_and_round_trips(self) -> None:
        rng = np.random.default_rng(0)
        data = rng.standard_normal((16, 3)).astype(np.float32)
        data[:, 1] = 10_000.0
        op = StandardizeOperator.from_data(data, reduce_axes=0, constant_features="unit_scale")
        stats = op.get_statistics()
        assert stats is not None
        np.testing.assert_array_equal(np.asarray(stats["std"])[1], np.float32(1.0))
        x = jnp.asarray(data)
        z = op.transform(x)
        np.testing.assert_array_equal(np.asarray(z[:, 1]), np.zeros(16, dtype=np.float32))
        back = op.inverse_transform(z)
        np.testing.assert_array_equal(
            np.asarray(back[:, 1]), np.full(16, 10_000.0, dtype=np.float32)
        )
        # Finite under nnx.jit, vmap, and grad.
        grad_x = jax.grad(lambda v: jnp.sum(op.transform(v)))(x)
        assert bool(jnp.all(jnp.isfinite(grad_x)))
        np.testing.assert_array_equal(np.asarray(grad_x[:, 1]), np.ones(16, dtype=np.float32))

    def test_accepts_genuine_small_sample_float64_and_large_mean_unit_scale(self) -> None:
        with jax.enable_x64(True):
            small_spread = 1.0 + np.linspace(0.0, 5e-13, 10, dtype=np.float64)[:, None]
            op = StandardizeOperator.from_data(small_spread, reduce_axes=0)
            stats = op.get_statistics()
            assert stats is not None
            assert stats["std"].dtype == jnp.float64
            assert float(stats["std"][0]) > 0.0

            op_large = StandardizeOperator(
                StandardizeOperatorConfig(),
                mean=np.array([1e15], dtype=np.float64),
                std=np.array([1.0], dtype=np.float64),
            )
            assert op_large.get_statistics() is not None

    def test_from_data_accepts_python_lists_and_matches_apply_dtype(self) -> None:
        # Python lists must work (converted via np.asarray first).
        op_list = StandardizeOperator.from_data([[1.0, 10.0], [3.0, 14.0]], reduce_axes=0)
        stats_list = op_list.get_statistics()
        assert stats_list is not None
        np.testing.assert_array_equal(
            np.asarray(stats_list["mean"]), np.array([2.0, 12.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(stats_list["std"]), np.array([1.0, 2.0], dtype=np.float32)
        )

        # int64 beyond int32 range must be refused while x64 is off (avoids silent wrap in apply).
        huge_int64 = np.array([[2**40], [2**40 + 3]], dtype=np.int64)
        with pytest.raises(ValueError, match="canonical JAX dtype"):
            StandardizeOperator.from_data(huge_int64, reduce_axes=0)

        # float64 values that collapse to constant in float32 must be detected when x64 is off.
        collapsed = (1e8 + np.linspace(0.0, 1e-4, 1_000, dtype=np.float64))[:, None]
        with pytest.raises(ValueError, match="zero or degenerate variance"):
            StandardizeOperator.from_data(collapsed, reduce_axes=0)

        # int32 timestamps near 1.7e9 round to float32 in apply; fitting on working dtype
        # yields unit standardized std rather than 0.086.
        ts = (1_700_000_000 + np.arange(1_000, dtype=np.int32))[:, None]
        op_ts = StandardizeOperator.from_data(ts, reduce_axes=0)
        z_ts = op_ts.transform(jnp.asarray(ts))
        assert_forward_error(
            jnp.std(z_ts, axis=0),
            np.ones(1, dtype=np.float64),
            condition=1.0,
            what="int32 timestamp standardized std",
        )

    @pytest.mark.parametrize(
        "bad_data",
        [np.array([[True], [False]]), np.array([[1 + 2j], [3 + 4j]], dtype=np.complex64)],
    )
    def test_from_data_rejects_bool_and_complex(self, bad_data: np.ndarray) -> None:
        with pytest.raises(TypeError, match="real integer or floating"):
            StandardizeOperator.from_data(bad_data, reduce_axes=0)

    def test_rejects_constant_large_magnitude_channel(self) -> None:
        # Constant channel at magnitude 1e4 can carry floating-point rounding residue
        # around 1e-12 when std is computed; scale-relative guard must still fail fast.
        rng = np.random.default_rng(0)
        data = rng.standard_normal((16, 3, 4, 4)).astype(np.float64)
        data[:, 1, :, :] = 10_000.0
        with pytest.raises(ValueError, match="zero or degenerate variance"):
            StandardizeOperator.from_data(
                data,
                reduce_axes=(0, 2, 3),
                keepdims=True,
                squeeze_batch_axis=True,
                config=StandardizeOperatorConfig(field_key="x"),
            )

    @pytest.mark.parametrize(
        ("const_val", "shape"),
        [
            (0.1, (500_000, 4)),
            (0.7, (131_072, 8)),
            (10_000.1, (500_000, 4)),
            (987_654.321, (500_000, 4)),
        ],
    )
    def test_rejects_constant_float64_columns_at_large_sample_counts(
        self, const_val: float, shape: tuple[int, int]
    ) -> None:
        # Constant float64 arrays at large N accumulate summation residue > 1e-12 * |mean|;
        # the N-dependent Chan-Golub-LeVeque bound must reject every column.
        data = np.full(shape, const_val, dtype=np.float64)
        with pytest.raises(ValueError, match="zero or degenerate variance"):
            StandardizeOperator.from_data(data, reduce_axes=0)

    def test_chunked_chan_welford_matches_full_float64_reference(self) -> None:
        # (300_000, 4) = 1.2M elements > _CHAN_WELFORD_CHUNK_ELEMENTS (2^20),
        # exercising the multi-chunk Chan-Welford merge path.
        rng = np.random.default_rng(123)
        data = rng.normal(loc=100.0, scale=2.5, size=(300_000, 4)).astype(np.float32)
        op = StandardizeOperator.from_data(data, reduce_axes=0)
        stats = op.get_statistics()
        assert stats is not None
        assert stats["mean"].dtype == jnp.float32
        data64 = data.astype(np.float64)
        ref_mean = np.mean(data64, axis=0)
        ref_std = np.std(data64, axis=0)
        mean_kappa = max(
            float(np.linalg.norm(np.mean(np.abs(data64), axis=0)) / np.linalg.norm(ref_mean)), 1.0
        )
        assert_forward_error(
            stats["mean"], ref_mean, condition=mean_kappa, what="chunked Chan-Welford mean"
        )
        std_kappa = max(
            float(
                np.linalg.norm(np.mean(np.abs(data64) + np.abs(ref_mean), axis=0) / ref_std)
                / np.linalg.norm(np.ones_like(ref_std))
            ),
            1.0,
        )
        assert_forward_error(
            stats["std"], ref_std, condition=std_kappa, what="chunked Chan-Welford std"
        )

    def test_rejects_subnormal_and_overflow_std_in_storage_dtype(self) -> None:
        with pytest.raises(ValueError, match="underflowed|subnormal"):
            StandardizeOperator(
                StandardizeOperatorConfig(),
                mean=np.array([0.0], dtype=np.float64),
                std=np.array([1e-40], dtype=np.float64),
            )
        with pytest.raises(ValueError, match="overflowed|non-finite"):
            StandardizeOperator(
                StandardizeOperatorConfig(),
                mean=np.array([0.0], dtype=np.float64),
                std=np.array([1e39], dtype=np.float64),
            )

    def test_rejects_traced_statistics_inside_jit(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(),
            mean=jnp.array([1.0]),
            std=jnp.array([2.0]),
        )

        @nnx.jit
        def bad_update(m: StandardizeOperator, s: jax.Array) -> None:
            m.set_statistics({"mean": jnp.array([1.0]), "std": s})

        with pytest.raises(ValueError, match="concrete host values"):
            bad_update(op, jnp.array([0.0]))

    def test_from_data_bfloat16_stores_float32_statistics(self) -> None:
        rng = np.random.default_rng(1)
        data = jnp.asarray(rng.normal(loc=123.7, scale=58.0, size=(64, 3)), dtype=jnp.bfloat16)
        op = StandardizeOperator.from_data(data, reduce_axes=0)
        stats = op.get_statistics()
        assert stats is not None
        assert stats["mean"].dtype == jnp.float32
        assert stats["std"].dtype == jnp.float32

    def test_output_spec_promotes_uint8_and_sets_target_key(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(field_key="image", target_key="norm_image"),
            mean=jnp.array([123.675, 116.28, 103.53]),
            std=jnp.array([58.395, 57.12, 57.375]),
        )
        in_spec = {
            "image": jax.ShapeDtypeStruct((4, 4, 3), jnp.uint8),
            "label": jax.ShapeDtypeStruct((), jnp.int32),
        }
        out_spec = op.output_spec(in_spec)
        assert out_spec["image"].dtype == jnp.uint8
        assert out_spec["norm_image"].dtype == jnp.float32
        assert out_spec["norm_image"].shape == (4, 4, 3)
        assert out_spec["label"].dtype == jnp.int32

    def test_scale_invariant_guard_accepts_trace_scale_data(self) -> None:
        # Data scaled by 1e-13 retains non-degenerate relative variance (std / |mean| ~ 6.7),
        # so the trace-scale abs_mean_floor (1e-30) must accept it.
        rng = np.random.default_rng(42)
        base = rng.normal(loc=0.3, scale=2.0, size=(32, 4))
        for scale in (1.0, 1e-10, 1e-13):
            op = StandardizeOperator.from_data(base * scale, reduce_axes=0)
            stats = op.get_statistics()
            assert stats is not None
            assert bool(jnp.all(stats["std"] > 0.0))

    def test_squeeze_batch_axis_only_drops_axis_zero_when_reduced(self) -> None:
        data = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)  # shape (1, 4)
        op = StandardizeOperator.from_data(
            data, reduce_axes=1, keepdims=True, squeeze_batch_axis=True
        )
        stats = op.get_statistics()
        assert stats is not None
        assert stats["mean"].shape == (1, 1)

    def test_set_statistics_validates_updates_and_is_atomic_on_error(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(field_key="x"),
            mean=jnp.array([1.0, 2.0]),
            std=jnp.array([0.5, 1.5]),
        )
        with pytest.raises(ValueError, match="zero or non-positive std"):
            op.set_statistics({"mean": jnp.array([1.0, 1000.0]), "std": jnp.array([0.5, 0.0])})
        stats = op.get_statistics()
        assert stats is not None
        # Exact dyadic float32 values unchanged after failed update.
        np.testing.assert_array_equal(
            np.asarray(stats["std"]), np.array([0.5, 1.5], dtype=np.float32)
        )

        # Valid update takes effect without recompiling under nnx.jit.
        @nnx.jit
        def run(mod: StandardizeOperator, v: jax.Array) -> jax.Array:
            return mod.transform(v)

        x = jnp.array([5.0, 6.0], dtype=jnp.float32)
        _ = run(op, x)
        op.set_statistics({"mean": jnp.array([3.0, 2.0]), "std": jnp.array([2.0, 4.0])})
        with expect_compiles(0):
            updated = run(op, x)
        # (5 - 3)/2 = 1.0, (6 - 2)/4 = 1.0 — exact power-of-two arithmetic.
        np.testing.assert_array_equal(np.asarray(updated), np.array([1.0, 1.0], dtype=np.float32))


class TestStandardizeOperatorDtypes:
    """Dtype promotion on integer inputs and precision preservation on floating inputs."""

    @pytest.mark.parametrize(
        ("mean_vals", "std_vals"),
        [
            ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]),
            ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ],
    )
    def test_uint8_input_promotes_to_floating_without_truncating_stats(
        self, mean_vals: list[float], std_vals: list[float]
    ) -> None:
        mean = np.array(mean_vals, dtype=np.float32)
        std = np.array(std_vals, dtype=np.float32)
        op = StandardizeOperator(StandardizeOperatorConfig(field_key="image"), mean=mean, std=std)
        img = jnp.array([128, 128, 128], dtype=jnp.uint8)
        out = op.transform(img)
        assert jnp.issubdtype(out.dtype, jnp.floating)
        assert bool(jnp.all(jnp.isfinite(out)))
        ref, kappa = _mixed_condition_standardize(np.asarray(img), mean, std)
        assert_forward_error(out, ref, condition=kappa, what="uint8 standardization")

    def test_int32_input_promotes_to_floating(self) -> None:
        mean = np.array([10.5, 20.25], dtype=np.float32)
        std = np.array([0.25, 0.5], dtype=np.float32)
        op = StandardizeOperator(StandardizeOperatorConfig(), mean=mean, std=std)
        values = jnp.array([[11, 21], [10, 20]], dtype=jnp.int32)
        out = op.transform(values)
        assert jnp.issubdtype(out.dtype, jnp.floating)
        ref, kappa = _mixed_condition_standardize(np.asarray(values), mean, std)
        assert_forward_error(out, ref, condition=kappa, what="int32 standardization")

    def test_bfloat16_preserves_dtype_with_promoted_intermediate(self) -> None:
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        op = StandardizeOperator(StandardizeOperatorConfig(), mean=mean, std=std)
        x_bf16 = jnp.array([128.0, 120.0, 100.0], dtype=jnp.bfloat16)
        out = op.transform(x_bf16)
        assert out.dtype == jnp.bfloat16
        ref, kappa = _mixed_condition_standardize(np.asarray(x_bf16, dtype=np.float64), mean, std)
        assert_forward_error(out, ref, condition=kappa, what="bfloat16 standardization")

    def test_float64_preserved_under_enable_x64(self) -> None:
        with jax.enable_x64(True):
            mean = jnp.array([1.123456789012345, -2.987654321098765], dtype=jnp.float64)
            std = jnp.array([0.333333333333333, 1.777777777777777], dtype=jnp.float64)
            op = StandardizeOperator(StandardizeOperatorConfig(), mean=mean, std=std)
            x = jnp.array([3.141592653589793, 2.718281828459045], dtype=jnp.float64)
            z = op.transform(x)
            assert z.dtype == jnp.float64
            ref, kappa = _mixed_condition_standardize(
                np.asarray(x, dtype=np.float64),
                np.asarray(mean, dtype=np.float64),
                np.asarray(std, dtype=np.float64),
            )
            assert_forward_error(z, ref, condition=kappa, what="float64 standardization")


class TestStandardizeOperatorBehaviorAndTransforms:
    """Forward, inverse, dotted paths, subtree, Maybe refusal, and NNX compatibility."""

    def test_batch_round_trip_with_inverse_operator(self) -> None:
        rng = np.random.default_rng(7)
        train = jnp.asarray(rng.normal(loc=5.0, scale=2.5, size=(32, 3, 4, 4)), dtype=jnp.float32)
        labels = jnp.arange(32, dtype=jnp.int32)
        op = StandardizeOperator.from_data(
            train,
            reduce_axes=(0, 2, 3),
            keepdims=True,
            squeeze_batch_axis=True,
            config=StandardizeOperatorConfig(field_key="x"),
        )
        batch = _make_batch(train, extra=labels)
        standardized = op(batch)

        train64 = np.asarray(train, dtype=np.float64)
        mean64 = np.mean(train64, axis=(0, 2, 3), keepdims=True)
        std64 = np.std(train64, axis=(0, 2, 3), keepdims=True)

        # Problem-conditioned bound on zero-centered channel means in float32.
        mean_kappa = np.max(np.mean(np.abs(train64) + np.abs(mean64), axis=(0, 2, 3)) / std64)
        f32_u = float(np.finfo(np.float32).eps) / 2.0
        assert float(jnp.max(jnp.abs(jnp.mean(standardized.data["x"], axis=(0, 2, 3))))) <= (
            30.0 * float(mean_kappa) * f32_u
        )

        # Standardized channel std against 1.0 using problem-conditioned sensitivity.
        std_kappa = float(
            np.max(np.sqrt(np.mean(((train64 - mean64) / std64) ** 2, axis=(0, 2, 3))))
        )
        assert_forward_error(
            jnp.std(standardized.data["x"], axis=(0, 2, 3)),
            np.ones(3, dtype=np.float64),
            condition=max(std_kappa, 1.0),
            what="standardized channel std",
        )
        # Unselected integer field is untouched.
        np.testing.assert_array_equal(np.asarray(standardized.data["label"]), np.asarray(labels))

        # .inverse is an OperatorModule that recovers the original batch.
        restored = op.inverse(standardized)
        rt_kappa = _mixed_condition_round_trip(train64, mean64)
        assert_forward_error(
            restored.data["x"],
            train64,
            condition=rt_kappa,
            what="StandardizeOperator inverse round-trip",
        )
        assert not op.inverse.inverse.config.invert

    def test_dotted_field_key_and_inverse_target_key_swap(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(field_key="obs.raw", target_key="obs.norm"),
            mean=jnp.array(2.0),
            std=jnp.array(4.0),
            name="nested_std",
        )
        elem = Element(data={"obs": {"raw": jnp.array([2.0, 10.0])}, "meta": jnp.array([7])})
        fwd = op.apply(elem)
        # Exact power-of-two arithmetic: (2-2)/4 = 0, (10-2)/4 = 2.
        np.testing.assert_array_equal(
            np.asarray(fwd.data["obs"]["norm"]), np.array([0.0, 2.0], dtype=np.float32)
        )
        inv = op.inverse
        assert inv.name == "nested_std"
        assert inv.config.field_key == "obs.norm"
        assert inv.config.target_key == "obs.raw"
        back = inv.apply(fwd)
        np.testing.assert_array_equal(
            np.asarray(back.data["obs"]["raw"]), np.array([2.0, 10.0], dtype=np.float32)
        )

    def test_subtree_mode_transforms_selected_leaves_and_leaves_unselected_maybe(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(subtree={"input": None, "target": None}),
            mean=jnp.array(2.0),
            std=jnp.array(4.0),
        )
        elem = Element(
            data={
                "input": jnp.array([2.0, 6.0]),
                "target": jnp.array([-2.0, 10.0]),
                "aux": Maybe(jnp.array([9.0]), jnp.array(True)),
            }
        )
        out = op.apply(elem)
        np.testing.assert_array_equal(
            np.asarray(out.data["input"]), np.array([0.0, 1.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(out.data["target"]), np.array([-1.0, 2.0], dtype=np.float32)
        )
        assert isinstance(out.data["aux"], Maybe)

        bad_elem = Element(
            data={"input": Maybe(jnp.array([2.0]), jnp.array(True)), "target": jnp.array([2.0])}
        )
        with pytest.raises(TypeError, match="Maybe"):
            op.apply(bad_elem)

    def test_full_tree_mode_standardizes_all_leaves_and_refuses_maybe(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(),
            mean=jnp.array(2.0),
            std=jnp.array(4.0),
        )
        elem = Element(data={"a": jnp.array([2.0, 6.0]), "b": jnp.array([-2.0, 10.0])})
        out = op.apply(elem)
        # Exact power-of-two arithmetic.
        np.testing.assert_array_equal(
            np.asarray(out.data["a"]), np.array([0.0, 1.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(out.data["b"]), np.array([-1.0, 2.0], dtype=np.float32)
        )
        back = op.inverse.apply(out)
        np.testing.assert_array_equal(np.asarray(back.data["a"]), np.asarray(elem.data["a"]))
        np.testing.assert_array_equal(np.asarray(back.data["b"]), np.asarray(elem.data["b"]))

        with pytest.raises(TypeError, match="Maybe"):
            op.apply(Element(data={"a": Maybe(jnp.array([2.0]), jnp.array(True))}))

    def test_nnx_jit_split_merge_and_jax_grad(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(field_key="x"),
            mean=jnp.array([1.0, -3.0]),
            std=jnp.array([2.0, 4.0]),
        )
        x = jnp.array([[3.0, 5.0], [1.0, -3.0]], dtype=jnp.float32)
        batch = _make_batch(x)

        @nnx.jit
        def run_both(mod: StandardizeOperator, b: Batch) -> jax.Array:
            return mod.inverse(mod(b)).data["x"]

        recovered = run_both(op, batch)
        # Exact dyadic float32 values: 1, -3, 2, 4, 3, 5.
        np.testing.assert_array_equal(np.asarray(recovered), np.asarray(x))

        graphdef, state = nnx.split(op)
        restored_op = nnx.merge(graphdef, state)
        np.testing.assert_array_equal(
            np.asarray(restored_op.transform(x)), np.asarray(op.transform(x))
        )

        # Exact derivatives of transform (1/std) and inverse_transform (std).
        grad_fwd = jax.grad(lambda v: jnp.sum(op.transform(v)))(x)
        grad_inv = jax.grad(lambda v: jnp.sum(op.inverse_transform(v)))(x)
        np.testing.assert_array_equal(
            np.asarray(grad_fwd), np.array([[0.5, 0.25], [0.5, 0.25]], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(grad_inv), np.array([[2.0, 4.0], [2.0, 4.0]], dtype=np.float32)
        )

    def test_graph_mode_false_compatibility(self) -> None:
        env = {**os.environ, "NNX_GRAPH_MODE": "false", "JAX_PLATFORMS": "cpu"}
        script = (
            "import jax, jax.numpy as jnp; "
            "from flax import nnx; "
            "from datarax.core import batch_ops; "
            "from datarax.operators import StandardizeOperator, StandardizeOperatorConfig; "
            "op = StandardizeOperator(StandardizeOperatorConfig(field_key='x'), "
            "mean=jnp.array([1.0, 2.0]), std=jnp.array([2.0, 4.0])); "
            "b = batch_ops.from_arrays({'x': jnp.array([[3.0, 6.0]])}); "
            "fn = nnx.jit(lambda m, batch: m.inverse(m(batch)).data['x']); "
            "out = fn(op, b); "
            "assert jnp.allclose(out, jnp.array([[3.0, 6.0]]))"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"NNX_GRAPH_MODE=false failed: {result.stderr}"


class TestStandardizeOperatorChannelAxisAndChunks:
    """1D channel_axis broadcasting, mixed-rank refusal, and streaming from_chunks."""

    def test_channel_axis_config_and_stats_validation(self) -> None:
        with pytest.raises(TypeError, match="channel_axis"):
            StandardizeOperatorConfig(channel_axis=True)
        with pytest.raises(TypeError, match="channel_axis"):
            StandardizeOperatorConfig(channel_axis=1.5)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="1D per-channel"):
            StandardizeOperator(
                StandardizeOperatorConfig(channel_axis=-1),
                mean=jnp.ones((1, 3)),
                std=jnp.ones((1, 3)),
            )

        op = StandardizeOperator(
            StandardizeOperatorConfig(channel_axis=-1),
            mean=jnp.array([1.0, 2.0, 3.0]),
            std=jnp.array([0.5, 1.0, 2.0]),
        )
        with pytest.raises(ValueError, match="1D per-channel"):
            op.set_statistics({"mean": jnp.ones((1, 3)), "std": jnp.ones((1, 3))})

    def test_channel_axis_fit_mutual_exclusion_and_errors(self) -> None:
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
        with pytest.raises(ValueError, match="mutually exclusive"):
            StandardizeOperator.from_data(data, reduce_axes=(0, 2, 3), channel_axis=1)
        with pytest.raises(ValueError, match="keepdims=True"):
            StandardizeOperator.from_data(data, channel_axis=1, keepdims=True)
        with pytest.raises(ValueError, match="squeeze_batch_axis=True"):
            StandardizeOperator.from_data(data, channel_axis=1, squeeze_batch_axis=True)
        with pytest.raises(ValueError, match="disagrees"):
            StandardizeOperator.from_data(
                data,
                channel_axis=1,
                config=StandardizeOperatorConfig(channel_axis=-1),
            )
        with pytest.raises(ValueError, match="at least a 2D array"):
            StandardizeOperator.from_data(np.array([1.0, 2.0, 3.0]), channel_axis=0)
        with pytest.raises(ValueError, match="out of bounds"):
            StandardizeOperator.from_data(data, channel_axis=5)

    def test_channel_axis_works_across_record_batch_and_rollout_ranks(self) -> None:
        rng = np.random.default_rng(11)
        train_nchw = rng.normal(loc=10.0, scale=3.0, size=(16, 3, 4, 5)).astype(np.float32)
        op = StandardizeOperator.from_data(
            train_nchw,
            channel_axis=1,
            config=StandardizeOperatorConfig(field_key="x"),
        )
        # Positive axis 1 on 4D (N, C, H, W) canonicalizes to trailing -3.
        assert op.config.channel_axis == -3
        stats = op.get_statistics()
        assert stats is not None
        assert stats["mean"].shape == (3,)
        assert stats["std"].shape == (3,)

        # Works on 4D batch via op(batch) (single-record apply sees 3D (C, H, W)).
        batch = _make_batch(jnp.asarray(train_nchw))
        out_batch = op(batch)
        assert out_batch.data["x"].shape == (16, 3, 4, 5)

        # Works on 3D single record, 4D batch, and 5D (B, T, C, H, W) rollout via transform.
        rollout = rng.normal(loc=10.0, scale=3.0, size=(2, 4, 3, 4, 5)).astype(np.float32)
        z_rollout = op.transform(jnp.asarray(rollout))
        assert z_rollout.shape == rollout.shape

        ref_mean = np.mean(train_nchw.astype(np.float64), axis=(0, 2, 3))
        ref_std = np.std(train_nchw.astype(np.float64), axis=(0, 2, 3))
        ref_z, kappa = _mixed_condition_standardize(
            rollout.astype(np.float64),
            ref_mean.reshape(1, 1, 3, 1, 1),
            ref_std.reshape(1, 1, 3, 1, 1),
        )
        assert_forward_error(z_rollout, ref_z, condition=kappa, what="5D channel_axis rollout")

        # Exact inverse round-trip on batch and 5D rollout.
        back_batch = op.inverse(out_batch)
        rt_kappa = _mixed_condition_round_trip(
            train_nchw.astype(np.float64), ref_mean.reshape(1, 3, 1, 1)
        )
        assert_forward_error(
            back_batch.data["x"],
            train_nchw.astype(np.float64),
            condition=rt_kappa,
            what="channel_axis batch inverse round-trip",
        )

        # output_spec validates channel size and preserves shape/dtype.
        spec_in = {"x": jax.ShapeDtypeStruct((3, 4, 5), jnp.float32)}
        spec_out = op.output_spec(spec_in)
        assert spec_out["x"] == jax.ShapeDtypeStruct((3, 4, 5), jnp.float32)

        with pytest.raises(ValueError, match="channel_axis=-3"):
            op.output_spec({"x": jax.ShapeDtypeStruct((4, 4, 5), jnp.float32)})
        with pytest.raises(ValueError, match="channel_axis=-3"):
            op.transform(jnp.ones((2, 4, 4, 5), dtype=jnp.float32))
        with pytest.raises(ValueError, match="out of bounds"):
            op.transform(jnp.ones((4, 5), dtype=jnp.float32))
        with pytest.raises(ValueError, match="0D array"):
            StandardizeOperator(
                StandardizeOperatorConfig(channel_axis=-1),
                mean=jnp.array([0.0]),
                std=jnp.array([1.0]),
            ).transform(jnp.asarray(1.0))

    def test_mixed_rank_and_shape_expansion_refused_in_apply_and_output_spec(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(field_key="x"),
            mean=jnp.ones((3, 1, 1), dtype=jnp.float32),
            std=jnp.ones((3, 1, 1), dtype=jnp.float32),
        )
        # 2D input with 3D stats would silently rank-promote without validation.
        with pytest.raises(ValueError, match="fewer dimensions"):
            op.transform(jnp.ones((4, 4), dtype=jnp.float32))
        with pytest.raises(ValueError, match="fewer dimensions"):
            op.output_spec({"x": jax.ShapeDtypeStruct((4, 4), jnp.float32)})

        # Same rank but stats axis > 1 over input axis == 1 would expand input shape.
        op_2d = StandardizeOperator(
            StandardizeOperatorConfig(field_key="x"),
            mean=jnp.ones((2, 3), dtype=jnp.float32),
            std=jnp.ones((2, 3), dtype=jnp.float32),
        )
        with pytest.raises(ValueError, match="would expand input shape"):
            op_2d.transform(jnp.ones((1, 3), dtype=jnp.float32))
        with pytest.raises(ValueError, match="would expand input shape"):
            op_2d.output_spec({"x": jax.ShapeDtypeStruct((1, 3), jnp.float32)})

    def test_channel_axis_jax_transforms_strict_dtype_and_debug_nans(self) -> None:
        op = StandardizeOperator(
            StandardizeOperatorConfig(channel_axis=-1),
            mean=jnp.array([1.0, -3.0, 2.0], dtype=jnp.float32),
            std=jnp.array([2.0, 4.0, 0.5], dtype=jnp.float32),
        )
        x = jnp.ones((4, 2, 3), dtype=jnp.float32)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):

            @nnx.jit
            def run_fwd(m: StandardizeOperator, v: jax.Array) -> jax.Array:
                return m.transform(v)

            with expect_compiles(1):
                z = run_fwd(op, x)
            with expect_compiles(0):
                z2 = run_fwd(op, x)
            np.testing.assert_array_equal(np.asarray(z), np.asarray(z2))

            grad_x = jax.grad(lambda v: jnp.sum(op.transform(v)))(x)
            expected_grad = np.broadcast_to(np.array([0.5, 0.25, 2.0], dtype=np.float32), (4, 2, 3))
            np.testing.assert_array_equal(np.asarray(grad_x), expected_grad)

            vmapped = jax.vmap(op.transform)(x)
            np.testing.assert_array_equal(np.asarray(vmapped), np.asarray(z))

    def test_from_chunks_matches_from_data_and_handles_edge_cases(self) -> None:
        rng = np.random.default_rng(99)
        data = rng.normal(loc=50.0, scale=4.0, size=(25, 3, 4, 4)).astype(np.float32)
        chunks = [data[:7], data[7:7], data[7:19], data[19:]]  # uneven + empty chunk

        op_full = StandardizeOperator.from_data(data, channel_axis=1)
        op_stream = StandardizeOperator.from_chunks(chunks, channel_axis=1)
        assert op_stream.config.channel_axis == -3
        full_stats = op_full.get_statistics()
        stream_stats = op_stream.get_statistics()
        assert full_stats is not None and stream_stats is not None

        data64 = data.astype(np.float64)
        ref_mean = np.mean(data64, axis=(0, 2, 3))
        ref_std = np.std(data64, axis=(0, 2, 3))
        mean_kappa = max(
            float(
                np.linalg.norm(np.mean(np.abs(data64), axis=(0, 2, 3))) / np.linalg.norm(ref_mean)
            ),
            1.0,
        )
        std_kappa = max(
            float(
                np.linalg.norm(
                    np.mean(
                        np.abs(data64) + np.abs(ref_mean.reshape(1, 3, 1, 1)),
                        axis=(0, 2, 3),
                    )
                    / ref_std
                )
                / np.linalg.norm(np.ones_like(ref_std))
            ),
            1.0,
        )
        assert_forward_error(
            stream_stats["mean"], ref_mean, condition=mean_kappa, what="from_chunks mean"
        )
        assert_forward_error(
            stream_stats["std"], ref_std, condition=std_kappa, what="from_chunks std"
        )

        # Empty int64 chunk followed by valid int64 chunk must not crash on min/max.
        int_chunks = [
            np.empty((0, 2), dtype=np.int64),
            np.array([[10, 20], [14, 28]], dtype=np.int64),
        ]
        op_int = StandardizeOperator.from_chunks(int_chunks)
        int_stats = op_int.get_statistics()
        assert int_stats is not None
        np.testing.assert_array_equal(
            np.asarray(int_stats["mean"]), np.array([12.0, 24.0], dtype=np.float32)
        )

        # Float64 preservation under x64 + strict dtype promotion.
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            f64 = rng.normal(loc=1e6, scale=1.5, size=(20, 2)).astype(np.float64)
            op_64 = StandardizeOperator.from_chunks([f64[:8], f64[8:]])
            s64 = op_64.get_statistics()
            assert s64 is not None
            assert s64["mean"].dtype == jnp.float64
            ref_f64_mean = np.mean(f64, axis=0)
            ref_f64_std = np.std(f64, axis=0)
            f64_mean_kappa = max(
                float(np.linalg.norm(np.mean(np.abs(f64), axis=0)) / np.linalg.norm(ref_f64_mean)),
                1.0,
            )
            f64_std_kappa = max(
                float(
                    np.linalg.norm(
                        np.mean(np.abs(f64) + np.abs(ref_f64_mean), axis=0) / ref_f64_std
                    )
                    / np.linalg.norm(np.ones_like(ref_f64_std))
                ),
                1.0,
            )
            assert_forward_error(
                s64["mean"], ref_f64_mean, condition=f64_mean_kappa, what="from_chunks float64 mean"
            )
            assert_forward_error(
                s64["std"], ref_f64_std, condition=f64_std_kappa, what="from_chunks float64 std"
            )

    def test_from_chunks_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="empty chunks"):
            StandardizeOperator.from_chunks([])
        with pytest.raises(ValueError, match="empty chunks"):
            StandardizeOperator.from_chunks([np.empty((0, 3), dtype=np.float32)])
        with pytest.raises(ValueError, match="axis 0"):
            StandardizeOperator.from_chunks([np.ones((2, 4), dtype=np.float32)], reduce_axes=1)
        with pytest.raises(ValueError, match="axis 0"):
            StandardizeOperator.from_chunks([np.ones((2, 4), dtype=np.float32)], channel_axis=0)
        with pytest.raises(ValueError, match="chunk rank"):
            StandardizeOperator.from_chunks(
                [np.ones((2, 3), dtype=np.float32), np.ones((2, 3, 1), dtype=np.float32)]
            )
        with pytest.raises(ValueError, match="non-reduced shape"):
            StandardizeOperator.from_chunks(
                [np.ones((2, 3), dtype=np.float32), np.ones((2, 4), dtype=np.float32)]
            )
        with pytest.raises(ValueError, match="chunk dtype"):
            StandardizeOperator.from_chunks(
                [np.ones((2, 3), dtype=np.float32), np.ones((2, 3), dtype=np.float64)]
            )

        # channel_axis vs config.channel_axis conflict fails fast on chunk 0.
        yielded = 0

        def _gen():
            nonlocal yielded
            for _ in range(5):
                yielded += 1
                yield np.ones((2, 3, 2, 2), dtype=np.float32)

        with pytest.raises(ValueError, match="disagrees"):
            StandardizeOperator.from_chunks(
                _gen(),
                channel_axis=1,
                config=StandardizeOperatorConfig(channel_axis=-1),
            )
        assert yielded == 1

        @jax.jit
        def bad_chunk(x: jax.Array) -> jax.Array:
            StandardizeOperator.from_chunks([x])
            return x

        with pytest.raises(ValueError, match="not JAX tracers"):
            bad_chunk(jnp.ones((2, 3), dtype=jnp.float32))

    def test_mixed_dtype_inputs_and_stats_under_strict_promotion(self) -> None:
        """Mixed-dtype stats and inputs trace cleanly under x64 + strict dtype promotion."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            op_mixed = StandardizeOperator(
                StandardizeOperatorConfig(),
                mean=np.array([1.0, 2.0], dtype=np.float32),
                std=np.array([2.0, 4.0], dtype=np.float64),
            )
            stats = op_mixed.get_statistics()
            assert stats is not None
            assert stats["mean"].dtype == jnp.float64
            assert stats["std"].dtype == jnp.float64

            op_f32 = StandardizeOperator(
                StandardizeOperatorConfig(),
                mean=np.array([1.0, 2.0], dtype=np.float32),
                std=np.array([2.0, 4.0], dtype=np.float32),
            )
            for dtype, expected_out in (
                (jnp.bfloat16, jnp.bfloat16),
                (jnp.float64, jnp.float64),
                (jnp.uint8, jnp.float32),
            ):
                x = jnp.array([[3, 6], [5, 10]], dtype=dtype)
                spec = op_f32.output_spec(jax.ShapeDtypeStruct(x.shape, x.dtype))
                assert spec.dtype == expected_out
                z = jax.jit(op_f32.transform)(x)
                assert z.dtype == expected_out
                assert bool(jnp.all(jnp.isfinite(z)))
                np.testing.assert_array_equal(
                    np.asarray(z), np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.dtype(expected_out))
                )
                round_trip = jax.jit(op_f32.inverse_transform)(z)
                assert round_trip.dtype == expected_out
                np.testing.assert_array_equal(
                    np.asarray(round_trip),
                    np.array([[3.0, 6.0], [5.0, 10.0]], dtype=np.dtype(expected_out)),
                )
