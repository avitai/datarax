"""Leakage-safe chronological splitting for sequential and windowed datasets.

Partitions window start indices along a time axis so no window crosses a split
boundary and an optional purge ``gap`` separates each training or validation
window from the following held-out range to eliminate autocorrelation leakage
(Lopez de Prado 2018, *Advances in Financial Machine Learning*, Ch. 7; cf.
scikit-learn ``TimeSeriesSplit(gap=...)``).

Each partition is returned as an exact ``range(first, stop, stride)`` in
``O(1)`` time and ``O(1)`` memory with arbitrary-precision Python integers (no
32-bit overflow), and maps directly to
``RangeSamplerConfig(start=r.start, stop=r.stop, step=r.step)``. Split
boundaries use Python's half-to-even ``round()``
(e.g. ``round(10 * 0.25) == 2``).

When composing with Grain's ``MapDataset``, apply the chronological index
selection *before* any ``.shuffle(seed=...)`` call (e.g.
``grain.MapDataset.source(split.train).map(records.__getitem__).shuffle(seed=0)``)
so shuffling never crosses temporal boundaries.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass


def _validate_geometry(n_steps: int, win: int, step: int, purge: int) -> None:
    """Validate integer window geometry and purge gap bounds."""
    if win < 1:
        msg = f"window_size must be >= 1, got {win}"
        raise ValueError(msg)
    if step < 1:
        msg = f"stride must be >= 1, got {step}"
        raise ValueError(msg)
    if n_steps < win:
        msg = f"series of length {n_steps} cannot hold a window of size {win}"
        raise ValueError(msg)
    if purge < 0:
        msg = f"gap must be non-negative, got {purge}"
        raise ValueError(msg)


def _validate_fractions(validation_fraction: float, test_fraction: float) -> None:
    """Validate split fraction ranges and non-empty training remainder."""
    if not (math.isfinite(validation_fraction) and 0.0 <= validation_fraction < 1.0):
        msg = f"validation_fraction must lie in [0, 1), got {validation_fraction}"
        raise ValueError(msg)
    if not (math.isfinite(test_fraction) and 0.0 <= test_fraction < 1.0):
        msg = f"test_fraction must lie in [0, 1), got {test_fraction}"
        raise ValueError(msg)
    if validation_fraction + test_fraction >= 1.0:
        msg = "validation_fraction + test_fraction must leave a non-empty training range"
        raise ValueError(msg)


def _closed_range(start: int, stop_inclusive: int, stride: int) -> range:
    """Construct a ``range`` covering ``start, start + stride, ... <= stop_inclusive``."""
    if start > stop_inclusive:
        return range(0, 0, stride)
    return range(start, stop_inclusive + 1, stride)


def _partition_windows(
    n_steps: int,
    validation_start: int,
    test_start: int,
    win: int,
    step: int,
    purge: int,
) -> tuple[range, range, range]:
    """Compute exact ``O(1)`` train, validation, and test window start ranges."""
    has_following_after_train = validation_start < n_steps
    has_test = test_start < n_steps
    has_validation = validation_start < test_start

    train_limit = validation_start - purge if has_following_after_train else validation_start
    val_limit = test_start - purge if has_test else test_start

    train = _closed_range(0, train_limit - win, step)
    if has_validation:
        first_val = ((validation_start + step - 1) // step) * step
        validation = _closed_range(first_val, val_limit - win, step)
    else:
        validation = range(0, 0, step)

    if has_test:
        first_test = ((test_start + step - 1) // step) * step
        test = _closed_range(first_test, n_steps - win, step)
    else:
        test = range(0, 0, step)

    return train, validation, test


def _check_non_empty_splits(
    train: range,
    validation: range,
    test: range,
    *,
    validation_fraction: float,
    test_fraction: float,
    n_steps: int,
    win: int,
    step: int,
    purge: int,
) -> None:
    """Fail fast when training or any requested held-out split has zero windows."""
    if len(train) == 0:
        msg = (
            f"training split is empty for num_steps={n_steps}, window_size={win}, "
            f"stride={step}, gap={purge}"
        )
        raise ValueError(msg)
    if validation_fraction > 0.0 and len(validation) == 0:
        msg = (
            f"requested validation split (validation_fraction={validation_fraction}) is empty "
            f"for num_steps={n_steps}, window_size={win}, stride={step}, gap={purge}"
        )
        raise ValueError(msg)
    if test_fraction > 0.0 and len(test) == 0:
        msg = (
            f"requested test split (test_fraction={test_fraction}) is empty "
            f"for num_steps={n_steps}, window_size={win}, stride={step}"
        )
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Chronological window-start partition with exact boundary-discard accounting.

    Attributes:
        train: Exact ``range`` of sorted window start indices wholly inside the
            training range (and separated by at least ``gap`` steps from the
            next held-out range).
        validation: Exact ``range`` of sorted window start indices wholly inside
            the validation range (and separated by at least ``gap`` steps from
            the test range when a test split is requested).
        test: Exact ``range`` of sorted window start indices wholly inside the
            test range.
        discarded: Count of candidate windows dropped for straddling a boundary or
            falling inside a purge gap. Always satisfies
            ``len(train) + len(validation) + len(test) + discarded == total_windows``.
        validation_start: Timestep index where the validation range begins.
        test_start: Timestep index where the test range begins.
    """

    train: range
    validation: range
    test: range
    discarded: int
    validation_start: int
    test_start: int


def temporal_split(
    num_steps: int,
    *,
    validation_fraction: float,
    test_fraction: float,
    window_size: int = 1,
    stride: int = 1,
    gap: int = 0,
) -> TemporalSplit:
    """Split window start indices chronologically with containment and purge gap.

    Every candidate window occupies the half-open interval
    ``[start, start + window_size)`` on the stride grid ``0, stride, 2*stride, ...``.
    A window is kept in a split only when its entire interval lies inside that
    split and, whenever another held-out split follows it, ends at least ``gap``
    steps before that following split begins.

    Split lengths are rounded with Python's half-to-even ``round()``. Computed
    in ``O(1)`` time and memory as exact ``range`` progressions without
    allocating ``O(num_steps)`` arrays or capping at 32-bit indices.

    Args:
        num_steps: Total length of the chronological axis (``>= window_size``).
        validation_fraction: Fraction of ``num_steps`` reserved for validation in ``[0, 1)``.
        test_fraction: Fraction of ``num_steps`` reserved for test (taken last) in ``[0, 1)``.
        window_size: Number of consecutive timesteps spanned by each window (``>= 1``).
        stride: Step size between consecutive candidate window starts (``>= 1``).
        gap: Number of timesteps purged before each held-out range (``>= 0``).

    Returns:
        :class:`TemporalSplit` holding exact ``range`` progressions for each
        split and the count of discarded candidate windows.

    Raises:
        TypeError: If ``num_steps``, ``window_size``, ``stride``, or ``gap`` is
            a ``bool`` or does not implement ``__index__`` (e.g. ``float``).
        ValueError: If geometry parameters are non-positive, ``gap < 0``,
            ``num_steps < window_size``, fractions are out of range, or rounding
            and purging leave the training split or any requested held-out split
            empty.
    """
    coerced: list[int] = []
    for arg_name, raw in (
        ("num_steps", num_steps),
        ("window_size", window_size),
        ("stride", stride),
        ("gap", gap),
    ):
        if isinstance(raw, bool):
            msg = f"{arg_name} must be an integer, got bool"
            raise TypeError(msg)
        try:
            coerced.append(operator.index(raw))
        except TypeError as exc:
            msg = f"{arg_name} must be an integer, got {type(raw).__name__}"
            raise TypeError(msg) from exc

    n_steps, win, step, purge = coerced
    _validate_geometry(n_steps, win, step, purge)
    _validate_fractions(validation_fraction, test_fraction)

    test_start = n_steps - int(round(n_steps * test_fraction))
    validation_start = test_start - int(round(n_steps * validation_fraction))
    if validation_start <= 0:
        msg = (
            f"validation_fraction={validation_fraction} and test_fraction={test_fraction} "
            f"leave no training range for num_steps={n_steps} after rounding"
        )
        raise ValueError(msg)

    train, validation, test = _partition_windows(
        n_steps, validation_start, test_start, win, step, purge
    )
    _check_non_empty_splits(
        train,
        validation,
        test,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        n_steps=n_steps,
        win=win,
        step=step,
        purge=purge,
    )

    total_windows = (n_steps - win) // step + 1
    discarded = total_windows - (len(train) + len(validation) + len(test))

    return TemporalSplit(
        train=train,
        validation=validation,
        test=test,
        discarded=discarded,
        validation_start=validation_start,
        test_start=test_start,
    )
