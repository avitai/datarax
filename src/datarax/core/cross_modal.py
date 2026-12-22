"""Cross-modal operator base classes.

This module provides base classes for operators that work across multiple modalities
(reading from multiple fields and producing combined outputs). CrossModalOperator
enables fusion, cross-attention, contrastive learning, and alignment operations.

Key Features:

- Multi-field input/output transformations
- Learnable fusion and attention mechanisms
- Compatible with JAX transformations (jit, vmap, grad)
- End-to-end differentiable cross-modal pipelines
- Support for contrastive learning and alignment

Examples:
    Deterministic fusion operator:

    ```python
    config = CrossModalOperatorConfig(
        input_fields=["image_embedding", "text_embedding"],
        output_fields=["fused_embedding"],
        operation="fusion"
    )
    operator = FusionOperator(config, rngs=nnx.Rngs(0))
    ```

    Stochastic contrastive operator:

    ```python
    config = CrossModalOperatorConfig(
        input_fields=["anchor_emb", "positive_emb"],
        output_fields=["similarity"],
        operation="contrastive",
        stochastic=True,
        stream_name="contrastive"
    )
    operator = ContrastiveOperator(config, rngs=nnx.Rngs(0, contrastive=1))
    ```
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from flax import nnx

from datarax.core.config import OperatorConfig
from datarax.core.field_paths import refuse_field_nodes
from datarax.core.operator import OperatorModule


logger = logging.getLogger(__name__)


def _normalize_field_names(fields: Sequence[str], param_name: str) -> tuple[str, ...]:
    """Validate a non-empty sequence of non-empty field names and return it as a tuple.

    Args:
        fields: Sequence of non-empty field name strings.
        param_name: Parameter name used in validation error messages.

    Returns:
        Immutable tuple of validated field names.

    Raises:
        ValueError: If ``fields`` is empty, a bare string, or contains non-string or empty entries.
    """
    if not fields or isinstance(fields, str):
        raise ValueError(f"{param_name} must be a non-empty list")

    normalized = tuple(fields)
    for field_name in normalized:
        if not isinstance(field_name, str) or not field_name:
            raise ValueError(f"All {param_name} must be non-empty strings, got {field_name}")
    return normalized


@dataclass(frozen=True)
class CrossModalOperatorConfig(OperatorConfig):
    """Configuration for cross-modal operators.

    Cross-modal operators read from MULTIPLE fields and may produce
    new combined fields. They can have learnable parameters and must
    be compatible with JAX transformations.

    Use Cases:

        - **Fusion**: Combine embeddings from different modalities
          Examples: [image_emb, text_emb] → joint_emb
        - **Cross-attention**: Attend from one modality to another
          Examples: [image_features, text_features] → attended_features
        - **Contrastive**: Compute similarity across modalities
          Examples: [image_emb, text_emb] → similarity_score
        - **Alignment**: Enforce cross-modal consistency
          Examples: [image_features, text_features] → alignment_loss

    Attributes:
        input_fields: Sequence of input field names to read from (stored as a tuple)
                     Examples: ("image_embedding", "text_embedding")
        output_fields: Sequence of output field names to write to (stored as a tuple)
                      Examples: ("fused_embedding", "similarity_score")
        operation: Cross-modal operation type
                  Common values: "fusion", "cross_attention", "contrastive", "alignment"
        validate_alignment: Whether to validate input field alignment
                          (e.g., check batch dimensions match)

    Validation Rules:

        - input_fields must be non-empty list of non-empty strings
        - output_fields must be non-empty list of non-empty strings
        - Inherits stochastic validation from OperatorConfig

    Examples:
        Simple fusion:

        ```python
        config = CrossModalOperatorConfig(
            input_fields=["image_emb", "text_emb"],
            output_fields=["fused_emb"]
        )
        ```

        Cross-attention with multiple outputs:

        ```python
        config = CrossModalOperatorConfig(
            input_fields=["query", "key", "value"],
            output_fields=["attended_output", "attention_weights"],
            operation="cross_attention"
        )
        ```

        Stochastic contrastive learning:

        ```python
        config = CrossModalOperatorConfig(
            input_fields=["anchor", "positive", "negative"],
            output_fields=["similarity"],
            operation="contrastive",
            stochastic=True,
            stream_name="contrastive"
        )
        ```
    """

    # Input fields (multiple modalities)
    # Use kw_only to allow required field after parent's optional fields
    input_fields: Sequence[str] = field(kw_only=True)

    # Output fields (may produce multiple outputs)
    output_fields: Sequence[str] = field(kw_only=True)

    # Cross-modal operation type
    operation: str = field(default="fusion", kw_only=True)

    # Whether to validate input field alignment
    validate_alignment: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        """Validate and normalize configuration parameters.

        Validates parent configuration (``OperatorConfig`` stochastic/statistics
        rules) and normalizes ``input_fields`` and ``output_fields`` to non-empty
        tuples of non-empty strings.
        """
        # Call parent validation first (statistics, stochastic rules)
        super().__post_init__()

        # Store as immutable tuples so frozen configs and NNX GraphDefs are hashable
        object.__setattr__(
            self, "input_fields", _normalize_field_names(self.input_fields, "input_fields")
        )
        object.__setattr__(
            self, "output_fields", _normalize_field_names(self.output_fields, "output_fields")
        )


class CrossModalOperator(OperatorModule):
    """Base class for cross-modal operators with learnable parameters.

    Operates across multiple fields within an Element, enabling:

        - Multi-modal fusion
        - Cross-modal attention
        - Contrastive learning
        - Cross-modal alignment

    Key Features:

        - Compatible with nnx.jit, jax.vmap, jax.grad
        - Supports learnable parameters via nnx.Param
        - End-to-end differentiable
        - Can be optimized jointly with model
        - Operates on Batch[Element] (inherited from OperatorModule)

    Inherited Features from OperatorModule:

        - **apply_batch()**: Automatically handles batched operations by calling apply()
      on each element. Override only if you need custom batch-level logic (e.g.,
      batch-level contrastive loss, cross-element attention). Default is sufficient
      for most element-wise cross-modal operations.

        - **Statistics**: apply() receives the operator's statistics through its stats
          parameter, for adaptive cross-modal operations such as batch-aware normalization
          of fused embeddings. Give them to the constructor (``statistics=``), or override
          compute_statistics() to derive them per batch.

    Subclass Implementation Pattern:
        ```python
        class FusionOperator(CrossModalOperator):
            def __init__(self, config: CrossModalOperatorConfig, *, rngs: nnx.Rngs | None = None):
                super().__init__(config, rngs=rngs)
                # Add learnable fusion parameters
                self.fusion_weights = nnx.Param(jnp.ones(len(config.input_fields)))

            def apply(self, element, key=None, stats=None):
                inputs = self._extract_inputs(element.data)
                fused = sum(w * emb for w, emb in zip(self.fusion_weights[...], inputs))
                return element.replace(data=self._store_outputs(element.data, [fused]))
        ```

    Subclasses provide specific cross-modal operations:

        - **FusionOperator**: Learned combination of embeddings
        - **CrossAttentionOperator**: Learnable query/key/value projections
        - **ContrastiveOperator**: Learnable projection heads and temperature

    Examples:
        Deterministic fusion:

        ```python
        fusion_op = FusionOperator(config, rngs=nnx.Rngs(0))
        ```

        Learnable cross-attention:

        ```python
        class LearnedCrossAttention(CrossModalOperator):
            def __init__(self, config, *, rngs, dim, num_heads):
                super().__init__(config, rngs=rngs)
                self.q_proj = nnx.Linear(dim, dim, rngs=rngs)
                self.k_proj = nnx.Linear(dim, dim, rngs=rngs)
                self.v_proj = nnx.Linear(dim, dim, rngs=rngs)
                self.num_heads = num_heads
        ```

        Whole-batch operator (each record compared with every other record), which overrides
        ``apply_batch`` instead of implementing ``apply``:

        ```python
        class BatchSimilarity(CrossModalOperator):
            def apply_batch(self, batch, keys, stats):
                first, second = self._extract_inputs(batch.data)
                similarity = first @ second.T  # (B, B): every pair in the batch
                return batch.replace(data=self._store_outputs(batch.data, [similarity]))
        ```
    """

    def __init__(  # noqa: DOC502
        self,
        config: CrossModalOperatorConfig,
        *,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize CrossModalOperator.

        Args:
            config: Cross-modal operator configuration (already validated)
            rngs: Random number generators (required if stochastic=True)
            name: Optional operator name

        Raises:
            ValueError: If stochastic=True but rngs is None
        """
        super().__init__(config, rngs=rngs, name=name)
        self.config: CrossModalOperatorConfig = config
        # Subclasses add learnable parameters here

    def _extract_inputs(self, data: dict) -> list[Any]:  # noqa: DOC502
        """Extract all input fields from data.

        Helper method for subclasses to safely extract multiple input fields.

        Args:
            data: Data dictionary containing fields

        Returns:
            List of input field values in order specified by config.input_fields

        Raises:
            KeyError: If any input field not found in data
            TypeError: If an input field is a ``Maybe``: fusing would use its fill value.

        Examples:
            ```python
            inputs = self._extract_inputs(data)
            image_emb, text_emb = inputs[0], inputs[1]  # Two inputs
            image_emb, text_emb, audio_emb = self._extract_inputs(data)  # Three inputs
            ```
        """
        inputs = [data[name] for name in self.config.input_fields]
        for name, value in zip(self.config.input_fields, inputs, strict=True):
            refuse_field_nodes(
                value, f"{type(self).__name__} fuses its input fields as arrays", (name,)
            )
        return inputs

    def _store_outputs(self, data: dict, outputs: list[Any]) -> dict:
        """Store output values in target fields.

        Helper method to store transformation results in output fields.
        Preserves all original data fields and adds new output fields.

        Args:
            data: Original data dictionary
            outputs: List of output values in order specified by config.output_fields

        Returns:
            New data dictionary with original fields preserved and output fields added

        Examples:
            ```python
            fused_emb = self._fuse(inputs)
            result = self._store_outputs(data, [fused_emb])  # Adds "fused_emb" field
            fused, similarity, alignment = self._process(inputs)
            result = self._store_outputs(data, [fused, similarity, alignment])
            ```
        """
        result = dict(data)
        for field_name, value in zip(self.config.output_fields, outputs, strict=False):
            result[field_name] = value
        return result
