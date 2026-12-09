"""Reversible standardization operator with scale-relative zero-variance fail-fast.

Provides :class:`StandardizeOperator` and :class:`StandardizeOperatorConfig` for
deterministic affine standardization ``(x - mean) / std`` and its exact inverse
``z * std + mean``. Statistics live in :class:`OperatorModule`'s ``nnx.Variable``
store in at least ``float32`` precision (matching Flax normalization layers) so
they compose cleanly with ``nnx.jit``, ``nnx.split``/``nnx.merge``,
``jax.vmap``, ``jax.grad``, and Orbax checkpoints without recompilation when
values change.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import core as jax_core
from jax.typing import ArrayLike
from jaxtyping import PyTree

from datarax.core.config import OperatorConfig
from datarax.core.element_batch import Element
from datarax.core.field_paths import get_field, set_field
from datarax.core.maybe import refuse_maybe
from datarax.core.operator import OperatorModule
from datarax.operators.map_operator import _is_maybe, MapOperator


# Conservative relative threshold for caller-supplied statistics when sample
# count N is unknown; from_data additionally applies the N-dependent
# Chan-Golub-LeVeque / scikit-learn _is_constant_feature bound.
DEGENERATE_RELATIVE_TOLERANCE: float = 1e-12
# Trace-scale magnitude floor so small-unit physical quantities (e.g. 1e-13)
# retain scale-relative variance checks while exact zero-mean zero-std channels
# are still rejected.
DEFAULT_ABS_MEAN_FLOOR: float = 1e-30
_CHAN_WELFORD_CHUNK_ELEMENTS: int = 1 << 20  # ~8 MiB per float64 chunk


def _storage_dtype(value: ArrayLike) -> jnp.dtype:
    """Resolve floating JAX storage dtype (at least float32, matching Flax norms)."""
    raw_dtype = value.dtype if isinstance(value, jax.Array) else np.asarray(value).dtype
    if raw_dtype == jnp.float64 and jax.config.jax_enable_x64:
        return jnp.dtype(jnp.float64)
    return jnp.dtype(jnp.float32)


def _check_stored_dtype_finite_normal(
    mean_arr: jax.Array, std_arr: jax.Array, target_dtype: jnp.dtype
) -> None:
    """Verify statistics remain finite and above subnormal underflow after storage cast."""
    finfo = np.finfo(np.dtype(target_dtype))
    mean_stored = np.asarray(mean_arr)
    std_stored = np.asarray(std_arr)
    if not (np.all(np.isfinite(mean_stored)) and np.all(np.isfinite(std_stored))):
        msg = f"mean and std overflowed to non-finite values in storage dtype {target_dtype}"
        raise ValueError(msg)
    underflow = np.flatnonzero(std_stored <= finfo.tiny)
    if underflow.size > 0:
        msg = (
            f"indices {underflow.tolist()} underflowed to zero or subnormal std "
            f"(<= {finfo.tiny:g}) in storage dtype {target_dtype}"
        )
        raise ValueError(msg)


def _validate_mean_std(
    mean: ArrayLike,
    std: ArrayLike,
    *,
    relative_tolerance: float,
    abs_mean_floor: float,
) -> tuple[jax.Array, jax.Array]:
    """Convert and validate concrete ``(mean, std)`` statistics on host.

    Validates in host ``float64`` first, casts to the resolved storage dtype
    (at least ``float32``), and re-checks finiteness and normal range in the
    stored dtype so subnormal underflow (e.g. ``1e-40``) and overflow
    (e.g. ``1e39``) fail fast.

    Args:
        mean: Per-feature or per-channel mean array.
        std: Per-feature or per-channel standard deviation array.
        relative_tolerance: Scale-relative zero-variance floor.
        abs_mean_floor: Minimum magnitude floor applied to ``|mean|``.

    Returns:
        Validated ``(mean, std)`` as floating JAX arrays.

    Raises:
        ValueError: If inputs are JAX tracers, shapes differ, values are
            non-finite, or any entry has zero, degenerate, or underflowing std.
    """
    if isinstance(mean, jax_core.Tracer) or isinstance(std, jax_core.Tracer):
        msg = "StandardizeOperator statistics must be concrete host values, not JAX tracers"
        raise ValueError(msg)

    mean_host = np.asarray(mean, dtype=np.float64)
    std_host = np.asarray(std, dtype=np.float64)
    if mean_host.shape != std_host.shape:
        msg = f"mean and std must have matching shapes, got {mean_host.shape} vs {std_host.shape}"
        raise ValueError(msg)
    if not (np.all(np.isfinite(mean_host)) and np.all(np.isfinite(std_host))):
        msg = "mean and std must contain only finite values"
        raise ValueError(msg)
    if np.any(std_host < 0.0):
        msg = "std must be non-negative"
        raise ValueError(msg)
    scale = np.maximum(np.abs(mean_host), abs_mean_floor)
    degenerate = np.flatnonzero(std_host <= relative_tolerance * scale)
    if degenerate.size > 0:
        msg = (
            f"indices {degenerate.tolist()} have zero or degenerate variance "
            f"(std <= {relative_tolerance:g} * max(|mean|, {abs_mean_floor:g}))"
        )
        raise ValueError(msg)

    target_dtype = jnp.promote_types(_storage_dtype(mean), _storage_dtype(std))
    mean_arr = jnp.asarray(mean_host, dtype=target_dtype)
    std_arr = jnp.asarray(std_host, dtype=target_dtype)
    _check_stored_dtype_finite_normal(mean_arr, std_arr, target_dtype)
    return mean_arr, std_arr


def _check_sample_constant_features(mean64: np.ndarray, std64: np.ndarray, n_samples: int) -> None:
    """Reject constant features using the N-dependent Chan-Golub-LeVeque bound.

    Follows scikit-learn's ``_is_constant_feature``: a column of ``n`` identical
    float64 values can accumulate summation residue with variance up to
    ``n * eps * var + (n * |mean| * eps)^2``. This check is homogeneous in the
    data's units and catches constant float64 columns at arbitrary sample counts.
    """
    eps64 = float(np.finfo(np.float64).eps)
    var64 = std64**2
    bound = n_samples * eps64 * var64 + (n_samples * np.abs(mean64) * eps64) ** 2
    constant = np.flatnonzero(var64 <= bound)
    if constant.size > 0:
        msg = (
            f"indices {constant.tolist()} have zero or degenerate variance "
            f"(constant within float64 summation bound for n={n_samples})"
        )
        raise ValueError(msg)


def _normalize_reduce_axes(ndim: int, reduce_axes: int | tuple[int, ...]) -> tuple[int, ...]:
    """Normalize ``reduce_axes`` to a sorted tuple of non-negative axis indices."""
    raw = (reduce_axes,) if isinstance(reduce_axes, int) else tuple(reduce_axes)
    if not raw:
        msg = "reduce_axes must contain at least one axis"
        raise ValueError(msg)
    normalized: list[int] = []
    for axis in raw:
        if isinstance(axis, bool) or not isinstance(axis, int):
            msg = f"reduce_axes entries must be int, got {type(axis).__name__}"
            raise TypeError(msg)
        resolved = axis + ndim if axis < 0 else axis
        if not 0 <= resolved < ndim:
            msg = f"axis {axis} is out of bounds for array of dimension {ndim}"
            raise ValueError(msg)
        if resolved not in normalized:
            normalized.append(resolved)
    return tuple(sorted(normalized))


def _chunked_chan_welford(
    arr_host: np.ndarray, axes: tuple[int, ...], chunk_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Merge per-chunk float64 statistics via Chan, Golub & LeVeque (1983, Eq. 1.5a-b)."""
    n_total = 0
    mean_acc: np.ndarray | None = None
    m2_acc: np.ndarray | None = None
    for start in range(0, arr_host.shape[0], chunk_rows):
        chunk = np.asarray(arr_host[start : start + chunk_rows], dtype=np.float64)
        n_b = int(np.prod([chunk.shape[a] for a in axes]))
        mean_b = np.mean(chunk, axis=axes, keepdims=True)
        m2_b = np.sum((chunk - mean_b) ** 2, axis=axes, keepdims=True)
        if mean_acc is None or m2_acc is None:
            n_total, mean_acc, m2_acc = n_b, mean_b, m2_b
            continue
        n_next = n_total + n_b
        delta = mean_b - mean_acc
        mean_acc = mean_acc + delta * (n_b / n_next)
        m2_acc = m2_acc + m2_b + (delta**2) * (n_total * n_b / n_next)
        n_total = n_next
    if mean_acc is None or m2_acc is None or n_total == 0:
        msg = "Cannot fit StandardizeOperator on an empty array"
        raise ValueError(msg)
    return mean_acc, np.sqrt(m2_acc / n_total)


def _chan_welford_mean_std(
    arr_host: np.ndarray, axes: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute population ``(mean, std)`` in float64 via chunked Chan-Welford."""
    if arr_host.size == 0:
        msg = "Cannot fit StandardizeOperator on an empty array"
        raise ValueError(msg)

    if 0 in axes and arr_host.ndim >= 1:
        elems_per_row = max(1, int(np.prod(arr_host.shape[1:])))
        chunk_rows = max(1, _CHAN_WELFORD_CHUNK_ELEMENTS // elems_per_row)
        if chunk_rows < arr_host.shape[0]:
            return _chunked_chan_welford(arr_host, axes, chunk_rows)

    arr64 = np.asarray(arr_host, dtype=np.float64)
    mean64 = np.mean(arr64, axis=axes, keepdims=True)
    m2_64 = np.sum((arr64 - mean64) ** 2, axis=axes, keepdims=True)
    n_elem = int(np.prod([arr64.shape[a] for a in axes]))
    return mean64, np.sqrt(m2_64 / n_elem)


def _validate_non_negative_finite(value: float, name: str) -> None:
    """Validate that a scalar float threshold is finite and non-negative."""
    if not math.isfinite(value) or value < 0.0:
        msg = f"{name} must be finite and non-negative, got {value}"
        raise ValueError(msg)


@dataclass(frozen=True)
class StandardizeOperatorConfig(OperatorConfig):
    """Configuration for :class:`StandardizeOperator`.

    Attributes:
        field_key: Optional key (or dot-separated path) in ``element.data`` to
            standardize. Mutually exclusive with ``subtree``. When both are
            ``None``, applies to every array leaf in ``element.data``.
        target_key: Output key (or dot-separated path) in ``element.data`` when
            ``field_key`` is set. Defaults to ``field_key``.
        subtree: Optional nested dict mask with ``None`` leaves marking paths to
            transform (matching :class:`MapOperatorConfig` ``subtree`` syntax).
            Mutually exclusive with ``field_key``.
        relative_tolerance: Scale-relative zero-variance fail-fast threshold
            (``std <= relative_tolerance * max(|mean|, abs_mean_floor)``).
        abs_mean_floor: Lower magnitude floor applied to ``|mean|`` in the
            degenerate-variance guard (default ``1e-30``).
        invert: When ``True``, applies the inverse transform ``z * std + mean``.
    """

    field_key: str | None = None
    target_key: str | None = None
    subtree: PyTree | None = None
    relative_tolerance: float = DEGENERATE_RELATIVE_TOLERANCE
    abs_mean_floor: float = DEFAULT_ABS_MEAN_FLOOR
    invert: bool = False

    def __post_init__(self) -> None:
        """Validate deterministic-only, targeting, and tolerance invariants."""
        super().__post_init__()
        if self.stochastic:
            msg = "StandardizeOperator is strictly deterministic; set stochastic=False"
            raise ValueError(msg)
        _validate_non_negative_finite(self.relative_tolerance, "relative_tolerance")
        _validate_non_negative_finite(self.abs_mean_floor, "abs_mean_floor")
        if self.target_key is not None and self.field_key is None:
            msg = "target_key requires field_key to be set"
            raise ValueError(msg)
        if self.field_key is not None and self.subtree is not None:
            msg = "field_key and subtree are mutually exclusive"
            raise ValueError(msg)


class StandardizeOperator(OperatorModule):
    """Deterministic reversible affine standardization operator.

    Maps ``x -> (x - mean) / std`` in forward mode and ``z -> z * std + mean``
    in inverse mode (accessible via :attr:`inverse`). Statistics are stored in
    :class:`OperatorModule`'s ``nnx.Variable`` statistics container in at least
    ``float32`` precision and checked against degenerate variance at
    construction and on every :meth:`set_statistics` update (cf. scikit-learn
    ``StandardScaler``; refuses zero-variance channels rather than silently
    substituting a unit scale).
    """

    def __init__(
        self,
        config: StandardizeOperatorConfig,
        *,
        mean: ArrayLike,
        std: ArrayLike,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
        _validated: bool = False,
    ) -> None:
        """Initialize :class:`StandardizeOperator` with validated ``(mean, std)``.

        Args:
            config: Operator configuration.
            mean: Per-feature or per-channel mean fitted on training data.
            std: Per-feature or per-channel standard deviation fitted on training data.
            rngs: Optional RNGs (unused by this deterministic operator).
            name: Optional module name.
            _validated: Internal flag skipping redundant host validation when
                statistics were already validated (used by :meth:`from_data` and
                :attr:`inverse`).
        """
        if _validated:
            mean_arr, std_arr = jnp.asarray(mean), jnp.asarray(std)
        else:
            mean_arr, std_arr = _validate_mean_std(
                mean,
                std,
                relative_tolerance=config.relative_tolerance,
                abs_mean_floor=config.abs_mean_floor,
            )
        super().__init__(
            config,
            rngs=rngs,
            name=name,
            statistics={"mean": mean_arr, "std": std_arr},
        )
        self.config: StandardizeOperatorConfig = config

    @classmethod
    def from_data(
        cls,
        data: ArrayLike,
        *,
        reduce_axes: int | tuple[int, ...] = 0,
        keepdims: bool = False,
        squeeze_batch_axis: bool = False,
        config: StandardizeOperatorConfig | None = None,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
    ) -> StandardizeOperator:
        """Fit a :class:`StandardizeOperator` on training data only.

        Computes population ``mean`` and ``std`` in float64 on host using
        chunked Chan-Welford merges (Chan, Golub & LeVeque 1983), stores
        statistics in at least ``float32`` (``float64`` when ``data`` is
        ``float64`` and ``jax.enable_x64`` is active), and fails fast if any
        entry is constant within the sample-count-dependent float64 summation
        bound (cf. scikit-learn ``_is_constant_feature``) or fails the
        scale-relative and stored-dtype guards.

        Args:
            data: Training-split array.
            reduce_axes: Axes over which mean and standard deviation are reduced.
            keepdims: Retain reduced axes as size-1 dimensions for broadcasting.
            squeeze_batch_axis: When ``keepdims=True`` and axis ``0`` is in
                ``reduce_axes``, drop leading axis ``0`` so statistics broadcast
                directly onto single-record shapes in :meth:`apply`.
            config: Optional operator configuration (defaults to full-tree forward).
            rngs: Optional RNGs.
            name: Optional module name.

        Returns:
            Fitted :class:`StandardizeOperator`.
        """
        cfg = StandardizeOperatorConfig() if config is None else config
        target_dtype = _storage_dtype(data)
        arr_host = np.asarray(data)
        axes = _normalize_reduce_axes(arr_host.ndim, reduce_axes)
        n_samples = int(np.prod([arr_host.shape[a] for a in axes]))
        mean64, std64 = _chan_welford_mean_std(arr_host, axes)

        if not keepdims:
            mean64 = np.squeeze(mean64, axis=axes)
            std64 = np.squeeze(std64, axis=axes)
        elif squeeze_batch_axis and 0 in axes:
            mean64 = np.squeeze(mean64, axis=0)
            std64 = np.squeeze(std64, axis=0)

        _check_sample_constant_features(mean64, std64, n_samples)
        mean_arr, std_arr = _validate_mean_std(
            mean64,
            std64,
            relative_tolerance=cfg.relative_tolerance,
            abs_mean_floor=cfg.abs_mean_floor,
        )
        if mean_arr.dtype != target_dtype:
            mean_arr = jnp.asarray(mean64, dtype=target_dtype)
            std_arr = jnp.asarray(std64, dtype=target_dtype)
            _check_stored_dtype_finite_normal(mean_arr, std_arr, target_dtype)
        return cls(
            cfg,
            mean=mean_arr,
            std=std_arr,
            rngs=rngs,
            name=name,
            _validated=True,
        )

    def set_statistics(self, stats: Mapping[str, ArrayLike]) -> None:
        """Validate ``mean`` and ``std`` before updating stored statistics.

        Args:
            stats: Mapping with ``"mean"`` and ``"std"`` matching stored layout.

        Raises:
            ValueError: If keys are missing, inputs are tracers, or variance is
                zero/degenerate/underflowing.
        """
        if "mean" not in stats or "std" not in stats:
            msg = "StandardizeOperator statistics must contain 'mean' and 'std'"
            raise ValueError(msg)
        mean_arr, std_arr = _validate_mean_std(
            stats["mean"],
            stats["std"],
            relative_tolerance=self.config.relative_tolerance,
            abs_mean_floor=self.config.abs_mean_floor,
        )
        super().set_statistics({"mean": mean_arr, "std": std_arr})

    def _stats_pair(self, stats: dict[str, Any] | None = None) -> tuple[jax.Array, jax.Array]:
        resolved = self.get_statistics() if stats is None else stats
        if resolved is None:
            msg = "StandardizeOperator has no stored statistics"
            raise ValueError(msg)
        return resolved["mean"], resolved["std"]

    def _output_dtype_for(self, in_dtype: jnp.dtype) -> jnp.dtype:
        """Resolve output dtype for a given input array dtype."""
        if jnp.issubdtype(in_dtype, jnp.inexact):
            return jnp.dtype(in_dtype)
        mean, std = self._stats_pair()
        return jnp.result_type(in_dtype, mean.dtype, std.dtype, jnp.float32)

    def _apply_array(
        self, values: ArrayLike, mean: jax.Array, std: jax.Array, *, invert: bool
    ) -> jax.Array:
        """Apply affine transform with floating promotion and input-dtype preservation.

        Floating inputs compute in ``jnp.result_type(arr, mean, std)`` to avoid
        double-rounding in ``bfloat16``/``float16`` and cast once back to
        ``arr.dtype``. Non-floating inputs (such as ``uint8`` images or
        ``int32`` features) promote to floating without truncating statistics.
        """
        arr = jnp.asarray(values)
        is_inexact = jnp.issubdtype(arr.dtype, jnp.inexact)
        work_dtype = (
            jnp.result_type(arr.dtype, mean.dtype, std.dtype)
            if is_inexact
            else jnp.result_type(arr.dtype, mean.dtype, std.dtype, jnp.float32)
        )
        arr_w = arr.astype(work_dtype)
        mean_w = jnp.asarray(mean, dtype=work_dtype)
        std_w = jnp.asarray(std, dtype=work_dtype)
        result = arr_w * std_w + mean_w if invert else (arr_w - mean_w) / std_w
        return result.astype(arr.dtype) if is_inexact else result

    def transform(self, values: ArrayLike) -> jax.Array:
        """Apply forward standardization ``(values - mean) / std`` to an array.

        Args:
            values: Input array broadcast-compatible with stored ``mean`` and ``std``.

        Returns:
            Standardized JAX array.
        """
        mean, std = self._stats_pair()
        return self._apply_array(values, mean, std, invert=False)

    def inverse_transform(self, values: ArrayLike) -> jax.Array:
        """Apply exact inverse standardization ``values * std + mean`` to an array.

        Args:
            values: Standardized array broadcast-compatible with ``mean`` and ``std``.

        Returns:
            Denormalized JAX array.
        """
        mean, std = self._stats_pair()
        return self._apply_array(values, mean, std, invert=True)

    @property
    def inverse(self) -> StandardizeOperator:
        """Return a :class:`StandardizeOperator` applying the exact inverse transform.

        When ``target_key`` differs from ``field_key``, the inverse swaps
        ``field_key`` and ``target_key`` so ``op.inverse(op(batch))`` reads the
        standardized field and restores the original key.
        """
        mean, std = self._stats_pair()
        has_remap = self.config.target_key is not None
        inv_config = dataclasses.replace(
            self.config,
            field_key=self.config.target_key if has_remap else self.config.field_key,
            target_key=self.config.field_key if has_remap else None,
            invert=not self.config.invert,
        )
        return StandardizeOperator(inv_config, mean=mean, std=std, name=self.name, _validated=True)

    def output_spec(self, input_spec: PyTree) -> PyTree:
        """Return the output ``ShapeDtypeStruct`` PyTree for one record.

        Reflects floating promotion for non-floating inputs and adds
        ``target_key`` when remapping a field.

        Args:
            input_spec: ``jax.ShapeDtypeStruct`` per field of one record.

        Returns:
            Output record spec.
        """
        if self.config.field_key is not None:
            field_key = self.config.field_key
            target_key = self.config.target_key or field_key
            source = get_field(input_spec, field_key)
            refuse_maybe(
                source,
                "StandardizeOperator transforms its field as an array",
                f"data[{field_key!r}]",
            )
            out_leaf = jax.ShapeDtypeStruct(source.shape, self._output_dtype_for(source.dtype))
            return set_field(input_spec, target_key, out_leaf)

        if self.config.subtree is not None:
            leaves_with_path, tree_def = jax.tree.flatten_with_path(input_spec, is_leaf=_is_maybe)
            updated_leaves: list[Any] = []
            for path, leaf in leaves_with_path:
                if not MapOperator._is_path_in_subtree_mask(path, self.config.subtree):
                    updated_leaves.append(leaf)
                    continue
                refuse_maybe(
                    leaf,
                    "StandardizeOperator transforms the array leaves it selects",
                    f"data{jax.tree_util.keystr(path)}",
                )
                updated_leaves.append(
                    jax.ShapeDtypeStruct(leaf.shape, self._output_dtype_for(leaf.dtype))
                )
            return jax.tree.unflatten(tree_def, updated_leaves)

        refuse_maybe(input_spec, "StandardizeOperator transforms array leaves", "data")
        return jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, self._output_dtype_for(leaf.dtype)),
            input_spec,
        )

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Standardize (or invert) one record.

        Args:
            element: Record without a batch axis.
            key: Unused (deterministic operator).
            stats: Batch statistics dictionary containing ``"mean"`` and ``"std"``.

        Returns:
            Transformed record with identity preserved.
        """
        del key
        mean, std = self._stats_pair(stats)
        invert = self.config.invert

        if self.config.field_key is not None:
            field_key = self.config.field_key
            target_key = self.config.target_key or field_key
            value = get_field(element.data, field_key)
            refuse_maybe(
                value,
                "StandardizeOperator transforms its field as an array",
                f"data[{field_key!r}]",
            )
            updated = self._apply_array(value, mean, std, invert=invert)
            return element.replace(data=set_field(element.data, target_key, updated))

        if self.config.subtree is not None:
            leaves_with_path, tree_def = jax.tree.flatten_with_path(element.data, is_leaf=_is_maybe)
            transformed: list[Any] = []
            for path, leaf in leaves_with_path:
                if not MapOperator._is_path_in_subtree_mask(path, self.config.subtree):
                    transformed.append(leaf)
                    continue
                refuse_maybe(
                    leaf,
                    "StandardizeOperator transforms the array leaves it selects",
                    f"data{jax.tree_util.keystr(path)}",
                )
                transformed.append(self._apply_array(leaf, mean, std, invert=invert))
            return element.replace(data=jax.tree.unflatten(tree_def, transformed))

        refuse_maybe(element.data, "StandardizeOperator transforms array leaves", "data")
        return element.replace(
            data=jax.tree.map(
                lambda leaf: self._apply_array(leaf, mean, std, invert=invert),
                element.data,
            )
        )
