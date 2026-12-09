"""Tests for leakage-safe chronological temporal_split with purge gap."""

from __future__ import annotations

import grain
import numpy as np
import pytest

from datarax.samplers import temporal_split, TemporalSplit


class TestTemporalSplit:
    """Containment, purge gap, O(1) range outputs, 64-bit indices, and Grain composition."""

    def test_zero_gap_enforces_strict_containment_and_accounting(self) -> None:
        split = temporal_split(
            100,
            validation_fraction=0.2,
            test_fraction=0.2,
            window_size=5,
            stride=1,
            gap=0,
        )
        assert isinstance(split, TemporalSplit)
        assert isinstance(split.train, range)
        assert isinstance(split.validation, range)
        assert isinstance(split.test, range)
        assert split.validation_start == 60
        assert split.test_start == 80
        # Every window [s, s + window_size) lies wholly inside its split.
        assert all(s + 5 <= split.validation_start for s in split.train)
        assert all(
            split.validation_start <= s and s + 5 <= split.test_start for s in split.validation
        )
        assert all(split.test_start <= s and s + 5 <= 100 for s in split.test)
        total_windows = len(range(0, 100 - 5 + 1, 1))
        assert len(split.train) + len(split.validation) + len(split.test) + split.discarded == (
            total_windows
        )
        assert split.discarded == 8  # 4 straddling val boundary + 4 straddling test boundary

    def test_range_equality_hashing_and_64bit_horizon_without_overflow(self) -> None:
        s1 = temporal_split(40, validation_fraction=0.2, test_fraction=0.2, window_size=2)
        s2 = temporal_split(40, validation_fraction=0.2, test_fraction=0.2, window_size=2)
        assert s1 == s2
        assert hash(s1) == hash(s2)

        # Exceeds int32 max (2**31 - 1) cleanly in O(1) time/memory with no overflow.
        n_large = 2**31 + 10
        big = temporal_split(
            n_large,
            validation_fraction=0.2,
            test_fraction=0.2,
            window_size=4,
            stride=2**29,
            gap=10,
        )
        assert big.train[-1] >= 0
        assert big.test[-1] < n_large
        assert big.test[0] >= big.test_start
        assert all(idx >= 0 for idx in big.train)
        assert all(idx >= 0 for idx in big.validation)
        assert all(idx >= 0 for idx in big.test)

    def test_gap_purges_autocorrelation_buffer_before_each_held_out_split(self) -> None:
        no_gap = temporal_split(
            100, validation_fraction=0.2, test_fraction=0.2, window_size=4, stride=1, gap=0
        )
        purged = temporal_split(
            100, validation_fraction=0.2, test_fraction=0.2, window_size=4, stride=1, gap=6
        )
        assert all(s + 4 + 6 <= purged.validation_start for s in purged.train)
        assert all(s + 4 + 6 <= purged.test_start for s in purged.validation)
        assert purged.discarded > no_gap.discarded
        assert len(purged.train) + len(purged.validation) + len(purged.test) + purged.discarded == (
            len(range(0, 100 - 4 + 1, 1))
        )

    def test_zero_test_fraction_does_not_purge_trailing_validation_windows(self) -> None:
        split = temporal_split(
            50, validation_fraction=0.2, test_fraction=0.0, window_size=3, stride=1, gap=4
        )
        assert len(split.test) == 0
        assert split.test_start == 50
        assert all(s + 3 + 4 <= split.validation_start for s in split.train)
        # Last validation window reaches the end of the timeline without trailing purge.
        assert split.validation[-1] == 50 - 3

    def test_zero_validation_fraction_purges_gap_before_test(self) -> None:
        split = temporal_split(
            50, validation_fraction=0.0, test_fraction=0.2, window_size=2, stride=1, gap=3
        )
        assert len(split.validation) == 0
        assert all(s + 2 + 3 <= split.test_start for s in split.train)
        assert all(s >= split.test_start for s in split.test)

    def test_stride_greater_than_one_reconciles_counts_with_exhaustive_reference(self) -> None:
        for stride in (1, 2, 3, 7):
            split = temporal_split(
                60,
                validation_fraction=0.25,
                test_fraction=0.25,
                window_size=5,
                stride=stride,
                gap=2,
            )
            starts = np.arange(0, 60 - 5 + 1, stride, dtype=np.int64)
            ends = starts + 5
            exp_train = starts[ends <= split.validation_start - 2]
            exp_val = starts[(starts >= split.validation_start) & (ends <= split.test_start - 2)]
            exp_test = starts[starts >= split.test_start]
            np.testing.assert_array_equal(np.asarray(split.train, dtype=np.int64), exp_train)
            np.testing.assert_array_equal(np.asarray(split.validation, dtype=np.int64), exp_val)
            np.testing.assert_array_equal(np.asarray(split.test, dtype=np.int64), exp_test)
            assert (
                len(split.train) + len(split.validation) + len(split.test) + split.discarded
                == starts.size
            )

    def test_grain_map_dataset_slice_before_shuffle_has_zero_leakage(self) -> None:
        split = temporal_split(
            80, validation_fraction=0.2, test_fraction=0.2, window_size=4, stride=1, gap=3
        )
        records = list(range(80))
        train_ds = grain.MapDataset.source(split.train).map(records.__getitem__).shuffle(seed=0)
        val_ds = grain.MapDataset.source(split.validation).map(records.__getitem__).shuffle(seed=1)
        test_ds = grain.MapDataset.source(split.test).map(records.__getitem__).shuffle(seed=2)

        train_steps = {s + offset for s in train_ds for offset in range(4)}
        val_steps = {s + offset for s in val_ds for offset in range(4)}
        test_steps = {s + offset for s in test_ds for offset in range(4)}

        assert train_steps.isdisjoint(val_steps)
        assert train_steps.isdisjoint(test_steps)
        assert val_steps.isdisjoint(test_steps)
        assert max(train_steps) + 3 < min(val_steps)
        assert max(val_steps) + 3 < min(test_steps)

    @pytest.mark.parametrize(
        ("num_steps", "val_frac", "test_frac", "window_size", "stride", "gap", "match"),
        [
            (3, 0.2, 0.2, 5, 1, 0, "cannot hold a window"),
            (20, 0.2, 0.2, 0, 1, 0, "window_size"),
            (20, 0.2, 0.2, 1, 0, 0, "stride"),
            (20, 0.2, 0.2, 1, 1, -1, "gap"),
            (20, -0.1, 0.2, 1, 1, 0, "validation_fraction"),
            (20, float("nan"), 0.2, 1, 1, 0, "validation_fraction"),
            (20, 0.6, 0.4, 1, 1, 0, "training"),
            # Rounding leaves no training range even though val_frac + test_frac < 1.
            (3, 0.5, 0.49, 1, 1, 0, "after rounding"),
            # Purge gap empties training and requested validation partitions.
            (100, 0.2, 0.2, 5, 1, 70, "training split is empty"),
            (100, 0.2, 0.2, 5, 1, 18, "requested validation split"),
            # Requested test range shorter than window_size.
            (20, 0.0, 0.1, 4, 1, 0, "requested test split"),
        ],
    )
    def test_rejects_invalid_arguments(
        self,
        num_steps: int,
        val_frac: float,
        test_frac: float,
        window_size: int,
        stride: int,
        gap: int,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            temporal_split(
                num_steps,
                validation_fraction=val_frac,
                test_fraction=test_frac,
                window_size=window_size,
                stride=stride,
                gap=gap,
            )

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"num_steps": 100.0}, "num_steps"),
            ({"num_steps": True}, "num_steps"),
            ({"window_size": 2.0}, "window_size"),
            ({"stride": 1.5}, "stride"),
            ({"gap": False}, "gap"),
        ],
    )
    def test_rejects_non_integer_geometry_arguments(
        self, kwargs: dict[str, object], match: str
    ) -> None:
        params: dict[str, object] = {
            "num_steps": 50,
            "validation_fraction": 0.2,
            "test_fraction": 0.2,
            "window_size": 2,
            "stride": 1,
            "gap": 0,
        }
        params.update(kwargs)
        with pytest.raises(TypeError, match=match):
            temporal_split(**params)  # type: ignore[arg-type]
