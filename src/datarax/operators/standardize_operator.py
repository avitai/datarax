"""Reversible standardization operator with Chan-Golub-LeVeque constant-feature detection.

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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import core as jax_core
from jax.typing import ArrayLike
from jaxtyping import PyTree
from numpy.typing import ArrayLike as NumpyArrayLike
from substrax.math import promote_dtypes, working_float_dtype

from datarax.core.config import OperatorConfig
from datarax.core.element_batch import Element
from datarax.core.field_paths import get_field, set_field
from datarax.core.maybe import refuse_maybe
from datarax.core.operator import OperatorModule
from datarax.operators.map_operator import _is_maybe, MapOperator


ConstantFeaturePolicy = Literal["raise", "unit_scale"]
_CONSTANT_FEATURE_POLICIES: tuple[str, ...] = ("raise", "unit_scale")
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
    target_dtype: jnp.dtype | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Convert and validate concrete ``(mean, std)`` statistics on host.

    Validates finiteness and strict positivity in host ``float64`` first, casts
    to the resolved storage dtype (at least ``float32``), and re-checks
    finiteness and normal range in the stored dtype so subnormal underflow
    (e.g. ``1e-40``) and overflow (e.g. ``1e39``) fail fast.

    Args:
        mean: Per-feature or per-channel mean array.
        std: Per-feature or per-channel standard deviation array.
        target_dtype: Optional explicit floating storage dtype.

    Returns:
        Validated ``(mean, std)`` as floating JAX arrays.

    Raises:
        ValueError: If inputs are JAX tracers, shapes differ, values are
            non-finite, or any entry has non-positive, subnormal, or
            overflowing std.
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
    non_positive = np.flatnonzero(std_host <= 0.0)
    if non_positive.size > 0:
        msg = f"indices {non_positive.tolist()} have zero or non-positive std"
        raise ValueError(msg)

    resolved_dtype = (
        promote_dtypes(_storage_dtype(mean), _storage_dtype(std))
        if target_dtype is None
        else target_dtype
    )
    mean_arr = jnp.asarray(mean_host, dtype=resolved_dtype)
    std_arr = jnp.asarray(std_host, dtype=resolved_dtype)
    _check_stored_dtype_finite_normal(mean_arr, std_arr, resolved_dtype)
    return mean_arr, std_arr


def _handle_sample_constant_features(
    mean64: np.ndarray,
    std64: np.ndarray,
    n_samples: int,
    *,
    constant_features: ConstantFeaturePolicy,
) -> np.ndarray:
    """Detect constant features via the Chan-Golub-LeVeque bound and apply policy.

    Follows scikit-learn's ``_is_constant_feature`` (Chan, Golub & LeVeque 1983):
    a column of ``n`` identical float64 values can accumulate summation residue
    with variance up to ``n * eps * var + (n * |mean| * eps)^2``. This bound is
    homogeneous in the data's units and stays fixed regardless of policy.

    When ``constant_features == "raise"``, raises ``ValueError`` (matching
    ``torchvision.transforms.functional.normalize``). When
    ``constant_features == "unit_scale"``, substitutes ``1.0`` on detected
    constant entries (matching scikit-learn ``_handle_zeros_in_scale`` and
    TensorFlow Transform ``scale_to_z_score``).
    """
    eps64 = float(np.finfo(np.float64).eps)
    var64 = std64**2
    bound = n_samples * eps64 * var64 + (n_samples * np.abs(mean64) * eps64) ** 2
    is_constant = var64 <= bound
    constant_idx = np.flatnonzero(is_constant)
    if constant_idx.size == 0:
        return std64
    if constant_features == "raise":
        msg = (
            f"indices {constant_idx.tolist()} have zero or degenerate variance "
            f"(constant within float64 summation bound for n={n_samples})"
        )
        raise ValueError(msg)
    return np.where(is_constant, 1.0, std64)


def _check_int_canonical_range(arr_host: np.ndarray, raw_dtype: Any, canon_dtype: Any) -> None:
    """Refuse integer arrays whose canonical JAX cast would silently wrap."""
    if canon_dtype == raw_dtype or arr_host.size == 0:
        return
    info = np.iinfo(np.dtype(canon_dtype))
    if int(np.min(arr_host)) < info.min or int(np.max(arr_host)) > info.max:
        msg = (
            f"integer data of dtype {raw_dtype} has values outside canonical JAX dtype "
            f"{canon_dtype} range [{info.min}, {info.max}]; enable jax_enable_x64 or "
            "rescale before fitting"
        )
        raise ValueError(msg)


def _resolve_fit_dtypes(arr_host: np.ndarray) -> tuple[Any, np.dtype[Any], jnp.dtype]:
    """Resolve canonical device dtype, apply working dtype, and storage dtype.

    Matches :func:`datarax.core.spec.device_spec` and :meth:`StandardizeOperator._apply_array`
    so :meth:`StandardizeOperator.from_data` fits on the exact numeric values ``apply`` will
    compute with, while refusing integer arrays whose canonical JAX cast would silently wrap.
    """
    raw_dtype = arr_host.dtype
    is_float = bool(jnp.issubdtype(raw_dtype, jnp.floating))
    is_int = bool(jnp.issubdtype(raw_dtype, jnp.integer))
    if not (is_float or is_int):
        msg = (
            f"StandardizeOperator.from_data requires real integer or floating data, got {raw_dtype}"
        )
        raise TypeError(msg)

    canon_dtype = jax.dtypes.canonicalize_dtype(raw_dtype)
    if is_int:
        _check_int_canonical_range(arr_host, raw_dtype, canon_dtype)

    x64 = bool(jax.config.jax_enable_x64)
    storage_dtype = jnp.dtype(jnp.float64 if (canon_dtype == jnp.float64 and x64) else jnp.float32)
    use_f64_work = x64 and canon_dtype in (jnp.float64, jnp.int64, jnp.uint64)
    work_dtype = np.dtype(np.float64 if use_f64_work else np.float32)
    return canon_dtype, work_dtype, storage_dtype


def _as_fit_float64(
    chunk: np.ndarray, *, canon_dtype: Any, work_dtype: np.dtype[Any]
) -> np.ndarray:
    """Cast a host chunk through canonical device dtype and apply working dtype to float64."""
    arr = chunk if chunk.dtype == canon_dtype else chunk.astype(canon_dtype)
    if arr.dtype != work_dtype:
        arr = arr.astype(work_dtype)
    return arr if arr.dtype == np.float64 else arr.astype(np.float64)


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


def _merge_chan_welford(
    n_a: int,
    mean_a: np.ndarray,
    m2_a: np.ndarray,
    n_b: int,
    mean_b: np.ndarray,
    m2_b: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Merge two float64 sample moments via Chan, Golub & LeVeque (1983, Eq. 1.5a-b)."""
    n_next = n_a + n_b
    delta = mean_b - mean_a
    mean_next = mean_a + delta * (n_b / n_next)
    m2_next = m2_a + m2_b + (delta**2) * (n_a * n_b / n_next)
    return n_next, mean_next, m2_next


def _normalize_channel_axis(ndim: int, channel_axis: int) -> int:
    """Normalize ``channel_axis`` to a non-negative axis index for an array of rank ``ndim``."""
    if isinstance(channel_axis, bool) or not isinstance(channel_axis, int):
        msg = f"channel_axis must be an int or None, got {type(channel_axis).__name__}"
        raise TypeError(msg)
    if ndim < 1:
        msg = "channel_axis requires an array of dimension at least 1, got 0D array"
        raise ValueError(msg)
    resolved = channel_axis + ndim if channel_axis < 0 else channel_axis
    if not 0 <= resolved < ndim:
        msg = f"channel_axis {channel_axis} is out of bounds for array of dimension {ndim}"
        raise ValueError(msg)
    return resolved


def _chunked_chan_welford(
    arr_host: np.ndarray,
    axes: tuple[int, ...],
    chunk_rows: int,
    *,
    canon_dtype: Any,
    work_dtype: np.dtype[Any],
) -> tuple[int, np.ndarray, np.ndarray]:
    """Merge per-chunk float64 moments via Chan, Golub & LeVeque (1983, Eq. 1.5a-b)."""
    n_total = 0
    mean_acc: np.ndarray | None = None
    m2_acc: np.ndarray | None = None
    for start in range(0, arr_host.shape[0], chunk_rows):
        chunk = _as_fit_float64(
            arr_host[start : start + chunk_rows],
            canon_dtype=canon_dtype,
            work_dtype=work_dtype,
        )
        n_b = int(np.prod([chunk.shape[a] for a in axes]))
        mean_b = np.mean(chunk, axis=axes, keepdims=True)
        m2_b = np.sum((chunk - mean_b) ** 2, axis=axes, keepdims=True)
        if mean_acc is None or m2_acc is None:
            n_total, mean_acc, m2_acc = n_b, mean_b, m2_b
            continue
        n_total, mean_acc, m2_acc = _merge_chan_welford(
            n_total, mean_acc, m2_acc, n_b, mean_b, m2_b
        )
    if mean_acc is None or m2_acc is None or n_total == 0:
        msg = "Cannot fit StandardizeOperator on an empty array"
        raise ValueError(msg)
    return n_total, mean_acc, m2_acc


def _resolve_fit_axes(
    ndim: int,
    *,
    reduce_axes: int | tuple[int, ...] | None,
    channel_axis: int | None,
    keepdims: bool,
    squeeze_batch_axis: bool,
) -> tuple[tuple[int, ...], int | None]:
    """Validate and resolve fit reduction axes and canonical trailing ``channel_axis``."""
    if channel_axis is not None:
        if reduce_axes is not None:
            msg = "channel_axis and reduce_axes are mutually exclusive"
            raise ValueError(msg)
        if keepdims or squeeze_batch_axis:
            msg = "channel_axis cannot be combined with keepdims=True or squeeze_batch_axis=True"
            raise ValueError(msg)
        kept = _normalize_channel_axis(ndim, channel_axis)
        axes = tuple(ax for ax in range(ndim) if ax != kept)
        if not axes:
            msg = (
                f"channel_axis={channel_axis} leaves no axes to reduce for a 1D array; "
                "pass at least a 2D array (batch + channel)"
            )
            raise ValueError(msg)
        return axes, kept - ndim
    return _normalize_reduce_axes(ndim, 0 if reduce_axes is None else reduce_axes), None


def _finalize_fit_stats(
    mean64: np.ndarray,
    std64: np.ndarray,
    *,
    axes: tuple[int, ...],
    n_samples: int,
    keepdims: bool,
    squeeze_batch_axis: bool,
    constant_features: ConstantFeaturePolicy,
    target_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Squeeze, apply constant-feature policy, and validate fitted float64 statistics."""
    if not keepdims:
        mean64 = np.squeeze(mean64, axis=axes)
        std64 = np.squeeze(std64, axis=axes)
    elif squeeze_batch_axis and 0 in axes:
        mean64 = np.squeeze(mean64, axis=0)
        std64 = np.squeeze(std64, axis=0)
    std64 = _handle_sample_constant_features(
        mean64,
        std64,
        n_samples,
        constant_features=constant_features,
    )
    return _validate_mean_std(mean64, std64, target_dtype=target_dtype)


def _chan_welford_moments(
    arr_host: np.ndarray,
    axes: tuple[int, ...],
    *,
    canon_dtype: Any,
    work_dtype: np.dtype[Any],
) -> tuple[int, np.ndarray, np.ndarray]:
    """Compute float64 sample count, mean, and centered sum-of-squares ``(n, mean, m2)``."""
    if arr_host.size == 0:
        msg = "Cannot fit StandardizeOperator on an empty array"
        raise ValueError(msg)

    if 0 in axes and arr_host.ndim >= 1:
        elems_per_row = max(1, int(np.prod(arr_host.shape[1:])))
        chunk_rows = max(1, _CHAN_WELFORD_CHUNK_ELEMENTS // elems_per_row)
        if chunk_rows < arr_host.shape[0]:
            return _chunked_chan_welford(
                arr_host,
                axes,
                chunk_rows,
                canon_dtype=canon_dtype,
                work_dtype=work_dtype,
            )

    arr64 = _as_fit_float64(arr_host, canon_dtype=canon_dtype, work_dtype=work_dtype)
    mean64 = np.mean(arr64, axis=axes, keepdims=True)
    m2_64 = np.sum((arr64 - mean64) ** 2, axis=axes, keepdims=True)
    n_elem = int(np.prod([arr64.shape[a] for a in axes]))
    return n_elem, mean64, m2_64


@dataclass
class _ChunkFitState:
    """Mutable float64 Chan-Welford accumulator across streamed host chunks."""

    axes: tuple[int, ...]
    trailing_channel_axis: int | None
    ndim: int
    kept_shape: tuple[int, ...]
    input_dtype: np.dtype[Any]
    canon_dtype: Any
    work_dtype: np.dtype[Any]
    target_dtype: jnp.dtype
    n_total: int = 0
    mean_acc: np.ndarray | None = None
    m2_acc: np.ndarray | None = None

    def _validate_chunk(self, arr_host: np.ndarray, *, check_dtype: bool) -> None:
        if arr_host.ndim != self.ndim:
            msg = f"chunk rank {arr_host.ndim} disagrees with prior chunk rank {self.ndim}"
            raise ValueError(msg)
        kept_shape = tuple(arr_host.shape[i] for i in range(self.ndim) if i not in self.axes)
        if kept_shape != self.kept_shape:
            msg = (
                f"chunk non-reduced shape {kept_shape} disagrees with prior shape {self.kept_shape}"
            )
            raise ValueError(msg)
        if check_dtype:
            if arr_host.dtype != self.input_dtype:
                msg = (
                    f"chunk dtype {arr_host.dtype} disagrees with prior chunk dtype "
                    f"{self.input_dtype}; cast chunks to a uniform dtype before fitting"
                )
                raise ValueError(msg)
            _resolve_fit_dtypes(arr_host)

    def update(self, arr_host: np.ndarray, *, check_dtype: bool = True) -> None:
        """Validate chunk shape/dtype and fold its float64 moments into the running state."""
        self._validate_chunk(arr_host, check_dtype=check_dtype)
        if arr_host.size == 0:
            return
        n_b, mean_b, m2_b = _chan_welford_moments(
            arr_host, self.axes, canon_dtype=self.canon_dtype, work_dtype=self.work_dtype
        )
        if self.mean_acc is None or self.m2_acc is None:
            self.n_total, self.mean_acc, self.m2_acc = n_b, mean_b, m2_b
            return
        self.n_total, self.mean_acc, self.m2_acc = _merge_chan_welford(
            self.n_total, self.mean_acc, self.m2_acc, n_b, mean_b, m2_b
        )


def _init_chunk_fit_state(
    arr_host: np.ndarray,
    *,
    reduce_axes: int | tuple[int, ...] | None,
    channel_axis: int | None,
    keepdims: bool,
    squeeze_batch_axis: bool,
) -> _ChunkFitState:
    """Initialize streaming chunk accumulator from the first chunk's shape and dtype."""
    axes, trailing = _resolve_fit_axes(
        arr_host.ndim,
        reduce_axes=reduce_axes,
        channel_axis=channel_axis,
        keepdims=keepdims,
        squeeze_batch_axis=squeeze_batch_axis,
    )
    if 0 not in axes:
        msg = "StandardizeOperator.from_chunks requires axis 0 to be reduced"
        raise ValueError(msg)
    canon_dtype, work_dtype, chunk_target = _resolve_fit_dtypes(arr_host)
    kept_shape = tuple(arr_host.shape[i] for i in range(arr_host.ndim) if i not in axes)
    state = _ChunkFitState(
        axes=axes,
        trailing_channel_axis=trailing,
        ndim=arr_host.ndim,
        kept_shape=kept_shape,
        input_dtype=arr_host.dtype,
        canon_dtype=canon_dtype,
        work_dtype=work_dtype,
        target_dtype=chunk_target,
    )
    state.update(arr_host, check_dtype=False)
    return state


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
        invert: When ``True``, applies the inverse transform ``z * std + mean``.
        channel_axis: Optional axis index for 1D per-channel statistics. When
            set, ``mean`` and ``std`` must be 1D ``(C,)`` and are reshaped to
            broadcast strictly along ``channel_axis`` for any input rank without
            silent rank promotion.
    """

    field_key: str | None = None
    target_key: str | None = None
    subtree: PyTree | None = None
    invert: bool = False
    channel_axis: int | None = None

    def __post_init__(self) -> None:
        """Validate deterministic-only and field-targeting invariants."""
        super().__post_init__()
        if self.stochastic:
            msg = "StandardizeOperator is strictly deterministic; set stochastic=False"
            raise ValueError(msg)
        if self.target_key is not None and self.field_key is None:
            msg = "target_key requires field_key to be set"
            raise ValueError(msg)
        if self.field_key is not None and self.subtree is not None:
            msg = "field_key and subtree are mutually exclusive"
            raise ValueError(msg)
        if self.channel_axis is not None and (
            isinstance(self.channel_axis, bool) or not isinstance(self.channel_axis, int)
        ):
            msg = f"channel_axis must be an int or None, got {type(self.channel_axis).__name__}"
            raise TypeError(msg)


class StandardizeOperator(OperatorModule):
    """Deterministic reversible affine standardization operator.

    Maps ``x -> (x - mean) / std`` in forward mode and ``z -> z * std + mean``
    in inverse mode (accessible via :attr:`inverse`). Statistics are stored in
    :class:`OperatorModule`'s ``nnx.Variable`` statistics container in at least
    ``float32`` precision and validated for finiteness, strict positivity, and
    normal representability in the stored dtype at construction and on every
    :meth:`set_statistics` update.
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

        Raises:
            ValueError: If ``mean``/``std`` fail validation or ``config.channel_axis``
                is set with non-1D statistics.
        """
        if _validated:
            mean_arr, std_arr = jnp.asarray(mean), jnp.asarray(std)
        else:
            mean_arr, std_arr = _validate_mean_std(mean, std)
        if config.channel_axis is not None and mean_arr.ndim != 1:
            msg = (
                f"channel_axis={config.channel_axis} requires 1D per-channel statistics, "
                f"got shape {mean_arr.shape}"
            )
            raise ValueError(msg)
        super().__init__(
            config,
            rngs=rngs,
            name=name,
            statistics={"mean": mean_arr, "std": std_arr},
        )
        self.config: StandardizeOperatorConfig = config

    @staticmethod
    def _resolve_fit_config(
        *,
        channel_axis: int | None,
        config: StandardizeOperatorConfig | None,
        constant_features: ConstantFeaturePolicy,
    ) -> tuple[StandardizeOperatorConfig, int | None]:
        if constant_features not in _CONSTANT_FEATURE_POLICIES:
            msg = (
                f"constant_features must be one of {_CONSTANT_FEATURE_POLICIES}, "
                f"got {constant_features!r}"
            )
            raise ValueError(msg)
        cfg = StandardizeOperatorConfig() if config is None else config
        resolved_channel_axis = cfg.channel_axis if channel_axis is None else channel_axis
        return cfg, resolved_channel_axis

    @staticmethod
    def _finalize_fit_channel_config(
        cfg: StandardizeOperatorConfig,
        *,
        ndim: int,
        explicit_channel_axis: int | None,
        trailing_channel_axis: int | None,
    ) -> StandardizeOperatorConfig:
        if trailing_channel_axis is None:
            return cfg
        if explicit_channel_axis is not None and cfg.channel_axis is not None:
            cfg_kept = _normalize_channel_axis(ndim, cfg.channel_axis)
            arg_kept = _normalize_channel_axis(ndim, explicit_channel_axis)
            if cfg_kept != arg_kept:
                msg = (
                    f"channel_axis={explicit_channel_axis} disagrees with "
                    f"config.channel_axis={cfg.channel_axis}"
                )
                raise ValueError(msg)
        return dataclasses.replace(cfg, channel_axis=trailing_channel_axis)

    @classmethod
    def from_data(  # noqa: DOC503, PLR0913  # TypeError raised by _resolve_fit_dtypes
        cls,
        data: ArrayLike | NumpyArrayLike,
        *,
        reduce_axes: int | tuple[int, ...] | None = None,
        channel_axis: int | None = None,
        keepdims: bool = False,
        squeeze_batch_axis: bool = False,
        constant_features: ConstantFeaturePolicy = "raise",
        config: StandardizeOperatorConfig | None = None,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
    ) -> StandardizeOperator:
        """Fit a :class:`StandardizeOperator` on training data only.

        Converts ``data`` to the canonical JAX dtype and floating working dtype
        that :meth:`apply` computes with (matching :func:`datarax.core.spec.device_spec`,
        and refusing integer inputs whose canonical cast would wrap), computes
        population ``mean`` and ``std`` in float64 on host using chunked
        Chan-Welford merges (Chan, Golub & LeVeque 1983), and detects constant
        entries using the sample-count-dependent float64 summation bound
        (scikit-learn ``_is_constant_feature``).

        Args:
            data: Training-split array or sequence.
            reduce_axes: Axes over which mean and standard deviation are reduced
                (defaults to ``0`` when ``channel_axis`` is ``None``). Mutually
                exclusive with ``channel_axis``.
            channel_axis: Optional channel axis to retain as 1D ``(C,)``
                statistics (reducing every other axis). Stored on the returned
                config as the canonical negative trailing index so both
                single-record :meth:`apply` and batched :meth:`transform` target
                the same channel dimension. Mutually exclusive with
                ``reduce_axes``, ``keepdims=True``, and ``squeeze_batch_axis=True``.
            keepdims: Retain reduced axes as size-1 dimensions for broadcasting.
            squeeze_batch_axis: When ``keepdims=True`` and axis ``0`` is in
                ``reduce_axes``, drop leading axis ``0`` so statistics broadcast
                directly onto single-record shapes in :meth:`apply`.
            constant_features: Policy for features detected as constant within
                the float64 summation bound: ``"raise"`` (default, matching
                ``torchvision.transforms.functional.normalize``) raises
                ``ValueError``; ``"unit_scale"`` (matching scikit-learn
                ``StandardScaler`` and TensorFlow Transform ``scale_to_z_score``)
                substitutes ``std = 1.0`` so constant features center to ``0.0``
                and invert cleanly.
            config: Optional operator configuration (defaults to full-tree forward).
            rngs: Optional RNGs.
            name: Optional module name.

        Returns:
            Fitted :class:`StandardizeOperator`.

        Raises:
            TypeError: If ``data`` has a non-numeric, boolean, or complex dtype,
                or ``channel_axis`` / ``reduce_axes`` is not an integer.
            ValueError: If ``data`` is a JAX tracer or empty, ``constant_features``
                is invalid, ``channel_axis`` conflicts with ``reduce_axes`` /
                ``keepdims`` / ``squeeze_batch_axis``, integer values overflow
                their canonical JAX dtype, or statistics are non-finite /
                constant under ``"raise"`` / subnormal.
        """
        cfg, resolved_channel_axis = cls._resolve_fit_config(
            channel_axis=channel_axis,
            config=config,
            constant_features=constant_features,
        )
        if isinstance(data, jax_core.Tracer):
            msg = "StandardizeOperator.from_data requires concrete host data, not a JAX tracer"
            raise ValueError(msg)

        arr_host = np.asarray(data)
        if arr_host.size == 0:
            msg = "Cannot fit StandardizeOperator on an empty array"
            raise ValueError(msg)
        canon_dtype, work_dtype, target_dtype = _resolve_fit_dtypes(arr_host)
        axes, trailing_channel_axis = _resolve_fit_axes(
            arr_host.ndim,
            reduce_axes=reduce_axes,
            channel_axis=resolved_channel_axis,
            keepdims=keepdims,
            squeeze_batch_axis=squeeze_batch_axis,
        )
        cfg = cls._finalize_fit_channel_config(
            cfg,
            ndim=arr_host.ndim,
            explicit_channel_axis=channel_axis,
            trailing_channel_axis=trailing_channel_axis,
        )
        n_samples, mean64, m2_64 = _chan_welford_moments(
            arr_host,
            axes,
            canon_dtype=canon_dtype,
            work_dtype=work_dtype,
        )
        mean_arr, std_arr = _finalize_fit_stats(
            mean64,
            np.sqrt(m2_64 / n_samples),
            axes=axes,
            n_samples=n_samples,
            keepdims=keepdims,
            squeeze_batch_axis=squeeze_batch_axis,
            constant_features=constant_features,
            target_dtype=target_dtype,
        )
        return cls(
            cfg,
            mean=mean_arr,
            std=std_arr,
            rngs=rngs,
            name=name,
            _validated=True,
        )

    @classmethod
    def from_chunks(  # noqa: DOC503, PLR0913  # TypeError raised by _resolve_fit_dtypes
        cls,
        chunks: Iterable[ArrayLike | NumpyArrayLike],
        *,
        reduce_axes: int | tuple[int, ...] | None = None,
        channel_axis: int | None = None,
        keepdims: bool = False,
        squeeze_batch_axis: bool = False,
        constant_features: ConstantFeaturePolicy = "raise",
        config: StandardizeOperatorConfig | None = None,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
    ) -> StandardizeOperator:
        """Fit a :class:`StandardizeOperator` by streaming chunks without full materialization.

        Each chunk is reduced in float64 and merged via Chan, Golub & LeVeque
        (1983, Eq. 1.5a-b). Axis ``0`` must be among the reduced axes so chunks
        represent slices along the sample/batch dimension.

        Args:
            chunks: Iterable of concrete host arrays sharing rank and non-reduced
                dimension sizes.
            reduce_axes: Axes over which to reduce (must include axis ``0``;
                defaults to ``0`` when ``channel_axis`` is ``None``). Mutually
                exclusive with ``channel_axis``.
            channel_axis: Optional non-batch channel axis to retain as 1D ``(C,)``
                statistics (stored as canonical negative trailing index). Mutually
                exclusive with ``reduce_axes``, ``keepdims=True``, and
                ``squeeze_batch_axis=True``.
            keepdims: Retain reduced axes as size-1 dimensions for broadcasting.
            squeeze_batch_axis: Drop leading axis ``0`` when ``keepdims=True``.
            constant_features: Policy for constant features (``"raise"`` or ``"unit_scale"``).
            config: Optional operator configuration.
            rngs: Optional RNGs.
            name: Optional module name.

        Returns:
            Fitted :class:`StandardizeOperator`.

        Raises:
            TypeError: If any chunk has a non-numeric, boolean, or complex dtype.
            ValueError: If ``chunks`` yields no data, axis ``0`` is not reduced,
                chunk ranks, non-reduced shapes, or dtypes disagree,
                ``channel_axis`` disagrees with ``config.channel_axis``, or
                fitted statistics fail validation.
        """
        cfg, resolved_channel_axis = cls._resolve_fit_config(
            channel_axis=channel_axis,
            config=config,
            constant_features=constant_features,
        )
        state: _ChunkFitState | None = None
        for raw_chunk in chunks:
            if isinstance(raw_chunk, jax_core.Tracer):
                msg = "StandardizeOperator.from_chunks requires concrete host data, not JAX tracers"
                raise ValueError(msg)
            arr_host = np.asarray(raw_chunk)
            if state is None:
                state = _init_chunk_fit_state(
                    arr_host,
                    reduce_axes=reduce_axes,
                    channel_axis=resolved_channel_axis,
                    keepdims=keepdims,
                    squeeze_batch_axis=squeeze_batch_axis,
                )
                cfg = cls._finalize_fit_channel_config(
                    cfg,
                    ndim=state.ndim,
                    explicit_channel_axis=channel_axis,
                    trailing_channel_axis=state.trailing_channel_axis,
                )
            else:
                state.update(arr_host)

        if state is None or state.mean_acc is None or state.m2_acc is None or state.n_total == 0:
            msg = "Cannot fit StandardizeOperator on empty chunks"
            raise ValueError(msg)

        mean_arr, std_arr = _finalize_fit_stats(
            state.mean_acc,
            np.sqrt(state.m2_acc / state.n_total),
            axes=state.axes,
            n_samples=state.n_total,
            keepdims=keepdims,
            squeeze_batch_axis=squeeze_batch_axis,
            constant_features=constant_features,
            target_dtype=state.target_dtype,
        )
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
            ValueError: If keys are missing, inputs are tracers, shape violates
                ``channel_axis``, or std is non-positive, non-finite, or
                subnormal in stored dtype.
        """
        if "mean" not in stats or "std" not in stats:
            msg = "StandardizeOperator statistics must contain 'mean' and 'std'"
            raise ValueError(msg)
        mean_arr, std_arr = _validate_mean_std(stats["mean"], stats["std"])
        if self.config.channel_axis is not None and mean_arr.ndim != 1:
            msg = (
                f"channel_axis={self.config.channel_axis} requires 1D per-channel statistics, "
                f"got shape {mean_arr.shape}"
            )
            raise ValueError(msg)
        super().set_statistics({"mean": mean_arr, "std": std_arr})

    def _stats_pair(self, stats: dict[str, Any] | None = None) -> tuple[jax.Array, jax.Array]:
        resolved = self.get_statistics() if stats is None else stats
        if resolved is None:
            msg = "StandardizeOperator has no stored statistics"
            raise ValueError(msg)
        return resolved["mean"], resolved["std"]

    def _broadcast_shape_for(
        self, input_shape: tuple[int, ...], stats_shape: tuple[int, ...]
    ) -> tuple[int, ...] | None:
        """Validate ``input_shape`` against ``stats_shape`` and return reshape target if needed."""
        channel_axis = self.config.channel_axis
        if channel_axis is not None:
            if len(stats_shape) != 1:
                msg = (
                    f"channel_axis={channel_axis} requires 1D per-channel statistics, "
                    f"got shape {stats_shape}"
                )
                raise ValueError(msg)
            ndim = len(input_shape)
            axis = _normalize_channel_axis(ndim, channel_axis)
            if input_shape[axis] != stats_shape[0]:
                msg = (
                    f"input shape {input_shape} has size {input_shape[axis]} along "
                    f"channel_axis={channel_axis}, expected {stats_shape[0]}"
                )
                raise ValueError(msg)
            return tuple(stats_shape[0] if i == axis else 1 for i in range(ndim))

        if len(input_shape) < len(stats_shape):
            msg = (
                f"input shape {input_shape} has fewer dimensions than statistics shape "
                f"{stats_shape}; set channel_axis or align statistics rank"
            )
            raise ValueError(msg)
        try:
            broadcast = np.broadcast_shapes(input_shape, stats_shape)
        except ValueError as exc:
            msg = (
                f"statistics shape {stats_shape} does not broadcast onto input shape {input_shape}"
            )
            raise ValueError(msg) from exc
        if broadcast != input_shape:
            msg = (
                f"statistics shape {stats_shape} would expand input shape {input_shape} to "
                f"{broadcast}; set channel_axis or align statistics shape"
            )
            raise ValueError(msg)
        return None

    def _output_dtype_for(self, in_dtype: jnp.dtype) -> jnp.dtype:
        """Resolve output dtype for a given input array dtype."""
        if jnp.issubdtype(in_dtype, jnp.inexact):
            return jnp.dtype(in_dtype)
        mean, std = self._stats_pair()
        return working_float_dtype(in_dtype, mean.dtype, std.dtype)

    def _output_leaf_spec(self, leaf: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        """Validate ``leaf.shape`` against stored statistics and return its output spec."""
        mean, _ = self._stats_pair()
        self._broadcast_shape_for(tuple(leaf.shape), tuple(mean.shape))
        return jax.ShapeDtypeStruct(leaf.shape, self._output_dtype_for(leaf.dtype))

    def _apply_array(
        self, values: ArrayLike, mean: jax.Array, std: jax.Array, *, invert: bool
    ) -> jax.Array:
        """Apply affine transform with shape validation, floating promotion, and dtype preservation.

        Floating inputs compute in ``jnp.result_type(arr, mean, std)`` to avoid
        double-rounding in ``bfloat16``/``float16`` and cast once back to
        ``arr.dtype``. Non-floating inputs (such as ``uint8`` images or
        ``int32`` features) promote to floating without truncating statistics.
        """
        arr = jnp.asarray(values)
        reshape_to = self._broadcast_shape_for(tuple(arr.shape), tuple(mean.shape))
        is_inexact = jnp.issubdtype(arr.dtype, jnp.inexact)
        work_dtype = (
            promote_dtypes(arr.dtype, mean.dtype, std.dtype)
            if is_inexact
            else working_float_dtype(arr.dtype, mean.dtype, std.dtype)
        )
        arr_w = arr.astype(work_dtype)
        mean_w = jnp.asarray(mean, dtype=work_dtype)
        std_w = jnp.asarray(std, dtype=work_dtype)
        if reshape_to is not None:
            mean_w = mean_w.reshape(reshape_to)
            std_w = std_w.reshape(reshape_to)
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
            out_leaf = self._output_leaf_spec(source)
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
                updated_leaves.append(self._output_leaf_spec(leaf))
            return jax.tree.unflatten(tree_def, updated_leaves)

        refuse_maybe(input_spec, "StandardizeOperator transforms array leaves", "data")
        return jax.tree.map(self._output_leaf_spec, input_spec)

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
