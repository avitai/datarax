"""Validation helpers shared by sampler configs."""

import logging
import operator

from substrax.validation import validate_positive_int


logger = logging.getLogger(__name__)


def validate_sampler_bounds(num_records: int | None, num_epochs: int) -> None:
    """Validate common sampler config bounds for record and epoch counts."""
    if num_records is None:
        raise ValueError("num_records is required")
    validate_positive_int(num_records, "num_records")
    if isinstance(num_epochs, bool):
        raise TypeError(f"num_epochs must be an integer, not bool (got {num_epochs!r})")
    try:
        epochs = operator.index(num_epochs)
    except TypeError as exc:
        raise TypeError(f"num_epochs must be an integer, got {type(num_epochs).__name__}") from exc
    if epochs != -1:
        validate_positive_int(epochs, "num_epochs")


def validate_seed(seed: int) -> None:
    """Validate a shuffle seed against Grain's accepted range ``[0, 2**32)``.

    Matches ``grain``'s own validation (``seed < 0 or seed.bit_length() > 32``),
    so a seed accepted here is accepted by Grain's ``IndexSampler``/shuffle.
    """
    if seed < 0 or seed >= 2**32:
        raise ValueError(f"seed must be in [0, 2**32), got {seed}")
