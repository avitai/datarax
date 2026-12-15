"""Record the per-record outputs of every operator kind, as a fixture to compare against.

A change to how a record's PRNG key reaches ``apply`` or how a batch is vectorized must not change
what an operator produces; this fixture makes that checkable entry by entry. Every entry calls the
operator on a batch whose rows are records ``INDICES`` of epoch ``EPOCH``, the path a pipeline
takes, and the shipped operators reach through their own overrides where they have one. A second
group runs two epochs of a shuffled pipeline, so the fixture also pins what shuffling and the
epoch counter feed the stages.

``CrepeF0Operator`` is deliberately absent: it needs pretrained weights that the test environment
does not carry, which would make this fixture depend on a download. ``tests/fixtures/crepe/``
covers that model.

Run it against a specific revision by pointing PYTHONPATH at that revision's ``src``, which the
script verifies before recording anything:

    git worktree add --detach /tmp/wt-baseline <commit>
    PYTHONPATH=/tmp/wt-baseline/src python scripts/generate_per_record_outputs.py \
        --expect-root /tmp/wt-baseline --out /tmp/baseline.npz
"""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

import datarax
from datarax.core import batch_ops
from datarax.core.config import (
    BatchMixOperatorConfig,
    ElementOperatorConfig,
    MapOperatorConfig,
)
from datarax.core.cross_modal import CrossModalOperator, CrossModalOperatorConfig
from datarax.core.element_batch import Element
from datarax.core.index_words import to_words
from datarax.core.modality import ModalityOperator, ModalityOperatorConfig
from datarax.core.operator import OperatorModule, require_key
from datarax.operators.batch_mix_operator import BatchMixOperator
from datarax.operators.composite_operator import (
    CompositeOperatorConfig,
    CompositeOperatorModule,
    CompositionStrategy,
)
from datarax.operators.element_operator import ElementOperator
from datarax.operators.map_operator import MapOperator
from datarax.operators.modality.audio.loudness_operator import LoudnessConfig, LoudnessOperator
from datarax.operators.modality.image.brightness_operator import (
    BrightnessOperator,
    BrightnessOperatorConfig,
)
from datarax.operators.modality.image.contrast_operator import (
    ContrastOperator,
    ContrastOperatorConfig,
)
from datarax.operators.modality.image.dropout_operator import DropoutOperator, DropoutOperatorConfig
from datarax.operators.modality.image.flip_operator import FlipOperator, FlipOperatorConfig
from datarax.operators.modality.image.noise_operator import NoiseOperator, NoiseOperatorConfig
from datarax.operators.modality.image.patch_dropout_operator import (
    PatchDropoutOperator,
    PatchDropoutOperatorConfig,
)
from datarax.operators.modality.image.random_crop_operator import (
    RandomCropOperator,
    RandomCropOperatorConfig,
)
from datarax.operators.modality.image.rotation_operator import (
    RotationOperator,
    RotationOperatorConfig,
)
from datarax.operators.probabilistic_operator import (
    ProbabilisticOperator,
    ProbabilisticOperatorConfig,
)
from datarax.operators.selector_operator import SelectorOperator, SelectorOperatorConfig
from datarax.pipeline.dag import name_records
from datarax.pipeline.pipeline import Pipeline
from datarax.sources.memory_source import MemorySource, MemorySourceConfig
from datarax.utils.external import ExternalAdapterConfig, ExternalLibraryAdapter, PureJaxAdapter


BATCH = 4
INDICES = to_words(jnp.arange(BATCH, dtype=jnp.int32) + 10)
EPOCH = jnp.int32(2)
IMAGE = jnp.linspace(0.1, 0.9, BATCH * 16 * 16 * 3, dtype=jnp.float32).reshape(BATCH, 16, 16, 3)
IMAGE_LABEL: dict[str, jax.Array] = {"image": IMAGE, "label": jnp.arange(BATCH, dtype=jnp.int32)}
IMAGE_ONLY: dict[str, jax.Array] = {"image": IMAGE}
# Tones at real frequencies plus broadband noise, so every FFT bin carries energy. This is not
# decoration: a tone alone leaves most bins at the loudness operator's 1e-20 power floor, where
# log10 turns one input ULP into 0.44 dB (measured 3.7e6x amplification, against 32x here) and
# float32 differs from a float64 reference by 8 dB. Such a value cannot be recorded and compared
# on another machine, because it is not a meaningful number on this one either.
# The tones are computed in float64 and rounded to float32 once. Their phase reaches 2811 radians,
# where one float32 ULP is 2.4e-4: in float32, a last-digit difference in how a backend divides by
# the sample rate becomes a different recording.
_AUDIO_TIME = np.arange(4096, dtype=np.float64) / 16000.0
_AUDIO_TONES = np.stack(
    [
        0.5 * np.sin(2 * np.pi * 220.0 * (index + 1) * _AUDIO_TIME)
        + 0.3 * np.sin(2 * np.pi * 437.0 * (index + 1) * _AUDIO_TIME)
        for index in range(BATCH)
    ]
)
_AUDIO_NOISE = np.random.default_rng(0).standard_normal((BATCH, 4096)) * 0.1
AUDIO: dict[str, jax.Array] = {"audio": jnp.asarray(_AUDIO_TONES + _AUDIO_NOISE, jnp.float32)}

PIPELINE_RECORDS = 16
PIPELINE_BATCH = 4


def rngs() -> nnx.Rngs:
    """Return the RNG state every entry builds its operator from."""
    return nnx.Rngs(0, augment=1, batch_mix=2, composite=3)


def stochastic_kwargs(stochastic: bool) -> dict[str, Any]:
    """Return the config fields that put an operator in stochastic mode."""
    return {"stochastic": True, "stream_name": "augment"} if stochastic else {}


def brightness(stochastic: bool) -> BrightnessOperator:
    """Return a brightness operator in the requested mode."""
    if stochastic:
        config = BrightnessOperatorConfig(field_key="image", **stochastic_kwargs(True))
    else:
        config = BrightnessOperatorConfig(field_key="image", brightness_delta=0.1)
    return BrightnessOperator(config, rngs=rngs())


def noise(mode: Literal["gaussian", "salt_pepper", "poisson"] = "gaussian") -> NoiseOperator:
    """Return a noise operator in the requested mode (noise is always stochastic)."""
    return NoiseOperator(
        NoiseOperatorConfig(field_key="image", mode=mode, **stochastic_kwargs(True)), rngs=rngs()
    )


class ShiftToTarget(ModalityOperator):
    """A modality operator that writes its result to ``target_key``."""

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Shift the field by a drawn amount, or by a fixed amount when deterministic."""
        data = element.data
        del stats
        image = self._extract_field(data, self.config.field_key)
        shift = jax.random.uniform(require_key(key, self), ()) if self.config.stochastic else 0.05
        return element.replace(
            data=self._remap_field(data, image + jnp.asarray(shift, image.dtype))
        )


class Fuse(CrossModalOperator):
    """A cross-modal operator that writes one new field from two inputs."""

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Combine the two input fields into the declared output field."""
        data = element.data
        del key, stats
        image, label = self._extract_inputs(data)
        fused = jnp.mean(image) + label.astype(image.dtype)
        return element.replace(data=self._store_outputs(data, [fused]))


def element_noise(element: Any, key: jax.Array) -> Any:
    """Add drawn noise to an element's image."""
    image = element.data["image"]
    noise = jax.random.normal(key, image.shape, dtype=image.dtype)
    return element.update_data({"image": image + 0.1 * noise})


def element_scale(element: Any, key: None) -> Any:
    """Scale an element's image: a deterministic function, handed no key."""
    del key
    return element.update_data({"image": element.data["image"] * 2.0})


def external_scale(data: dict[str, Any], key: None) -> dict[str, Any]:
    """Scale a raw data dict's image: a deterministic function, handed no key."""
    del key
    return {**data, "image": data["image"] * 2.0}


def external_noise(data: dict[str, Any], key: jax.Array) -> dict[str, Any]:
    """Add drawn noise to a raw data dict's image."""
    image = data["image"]
    noise = jax.random.normal(key, image.shape, dtype=image.dtype)
    return {**data, "image": image + 0.1 * noise}


def composite(strategy: CompositionStrategy, **extra: Any) -> CompositeOperatorModule:
    """Return a composite over one deterministic and one stochastic child."""
    children = [brightness(False), noise()]
    return CompositeOperatorModule(
        CompositeOperatorConfig(strategy=strategy, **extra), operators=children
    )


def bright_mean(data: dict[str, Any]) -> jax.Array:
    """Whether the image's mean exceeds the midpoint."""
    return jnp.mean(data["image"]) > 0.5


def always_on(operator: OperatorModule) -> ProbabilisticOperator:
    """Wrap an operator in a wrapper that always applies it."""
    return ProbabilisticOperator(
        ProbabilisticOperatorConfig(probability=1.0), operator=operator, rngs=rngs()
    )


def shared_rngs_pair(index: int) -> OperatorModule:
    """Return one of two stochastic operators built from a single Rngs, in build order."""
    shared = rngs()
    first = BrightnessOperator(
        BrightnessOperatorConfig(field_key="image", **stochastic_kwargs(True)), rngs=shared
    )
    second = NoiseOperator(
        NoiseOperatorConfig(field_key="image", **stochastic_kwargs(True)), rngs=shared
    )
    return (first, second)[index]


def operator_after_wrapper() -> OperatorModule:
    """Return an operator built from a shared Rngs after a probability=1.0 wrapper."""
    shared = rngs()
    always_on(
        BrightnessOperator(
            BrightnessOperatorConfig(field_key="image", **stochastic_kwargs(True)), rngs=shared
        )
    )
    return NoiseOperator(
        NoiseOperatorConfig(field_key="image", **stochastic_kwargs(True)), rngs=shared
    )


CASES: list[tuple[str, Callable[[], OperatorModule], dict[str, jax.Array]]] = [
    ("brightness deterministic", lambda: brightness(False), IMAGE_LABEL),
    ("brightness stochastic", lambda: brightness(True), IMAGE_LABEL),
    (
        "contrast deterministic",
        lambda: ContrastOperator(
            ContrastOperatorConfig(field_key="image", contrast_factor=1.2), rngs=rngs()
        ),
        IMAGE_LABEL,
    ),
    (
        "contrast stochastic",
        lambda: ContrastOperator(
            ContrastOperatorConfig(field_key="image", **stochastic_kwargs(True)), rngs=rngs()
        ),
        IMAGE_LABEL,
    ),
    (
        "dropout pixel stochastic",
        lambda: DropoutOperator(
            DropoutOperatorConfig(field_key="image", dropout_rate=0.3, **stochastic_kwargs(True)),
            rngs=rngs(),
        ),
        IMAGE_LABEL,
    ),
    (
        "dropout channel stochastic",
        lambda: DropoutOperator(
            DropoutOperatorConfig(
                field_key="image", dropout_rate=0.3, mode="channel", **stochastic_kwargs(True)
            ),
            rngs=rngs(),
        ),
        IMAGE_LABEL,
    ),
    ("noise gaussian stochastic", lambda: noise(), IMAGE_LABEL),
    ("noise salt_pepper stochastic", lambda: noise("salt_pepper"), IMAGE_LABEL),
    ("noise poisson stochastic", lambda: noise("poisson"), IMAGE_LABEL),
    (
        "patch dropout stochastic",
        lambda: PatchDropoutOperator(
            PatchDropoutOperatorConfig(
                field_key="image", num_patches=2, patch_size=(4, 4), **stochastic_kwargs(True)
            ),
            rngs=rngs(),
        ),
        IMAGE_LABEL,
    ),
    (
        "rotation deterministic",
        lambda: RotationOperator(RotationOperatorConfig(field_key="image", angle=10.0)),
        IMAGE_LABEL,
    ),
    (
        "rotation stochastic",
        lambda: RotationOperator(
            RotationOperatorConfig(field_key="image", **stochastic_kwargs(True)), rngs=rngs()
        ),
        IMAGE_LABEL,
    ),
    (
        "random crop deterministic",
        lambda: RandomCropOperator(
            RandomCropOperatorConfig(field_key="image", size=(12, 10), padding=(1, 2))
        ),
        IMAGE_LABEL,
    ),
    (
        "random crop stochastic",
        lambda: RandomCropOperator(
            RandomCropOperatorConfig(
                field_key="image", size=(16, 16), padding=4, **stochastic_kwargs(True)
            ),
            rngs=rngs(),
        ),
        IMAGE_LABEL,
    ),
    (
        "random crop stochastic reflect",
        lambda: RandomCropOperator(
            RandomCropOperatorConfig(
                field_key="image",
                size=(12, 14),
                padding=(2, 1, 3, 0),
                padding_mode="reflect",
                **stochastic_kwargs(True),
            ),
            rngs=rngs(),
        ),
        IMAGE_LABEL,
    ),
    (
        "flip horizontal",
        lambda: FlipOperator(FlipOperatorConfig(field_key="image")),
        IMAGE_LABEL,
    ),
    (
        "flip vertical",
        lambda: FlipOperator(FlipOperatorConfig(field_key="image", axis="vertical")),
        IMAGE_LABEL,
    ),
    (
        "probabilistic horizontal flip p=0.5",
        lambda: ProbabilisticOperator(
            ProbabilisticOperatorConfig(probability=0.5),
            operator=FlipOperator(FlipOperatorConfig(field_key="image")),
            rngs=rngs(),
        ),
        IMAGE_LABEL,
    ),
    (
        "map full-tree deterministic",
        lambda: MapOperator(MapOperatorConfig(), fn=lambda x, key: x * 2),
        IMAGE_ONLY,
    ),
    (
        "map full-tree stochastic",
        lambda: MapOperator(
            MapOperatorConfig(**stochastic_kwargs(True)),
            fn=lambda x, key: x + 0.1 * jax.random.normal(key, x.shape, dtype=x.dtype),
            rngs=rngs(),
        ),
        IMAGE_ONLY,
    ),
    (
        "map subtree stochastic",
        lambda: MapOperator(
            MapOperatorConfig(subtree={"image": None}, **stochastic_kwargs(True)),
            fn=lambda x, key: x + 0.1 * jax.random.normal(key, x.shape, dtype=x.dtype),
            rngs=rngs(),
        ),
        IMAGE_LABEL,
    ),
    (
        "element deterministic",
        lambda: ElementOperator(ElementOperatorConfig(), fn=element_scale),
        IMAGE_LABEL,
    ),
    (
        "element stochastic",
        lambda: ElementOperator(
            ElementOperatorConfig(**stochastic_kwargs(True)), fn=element_noise, rngs=rngs()
        ),
        IMAGE_LABEL,
    ),
    (
        "batch mix mixup",
        lambda: BatchMixOperator(BatchMixOperatorConfig(), rngs=rngs()),
        IMAGE_LABEL,
    ),
    (
        "batch mix cutmix",
        lambda: BatchMixOperator(BatchMixOperatorConfig(mode="cutmix"), rngs=rngs()),
        IMAGE_LABEL,
    ),
    (
        "external adapter stochastic",
        lambda: ExternalLibraryAdapter(ExternalAdapterConfig(), external_noise, rngs=rngs()),
        IMAGE_LABEL,
    ),
    (
        "external adapter deterministic",
        lambda: ExternalLibraryAdapter(
            ExternalAdapterConfig(stochastic=False, stream_name=None), external_scale
        ),
        IMAGE_LABEL,
    ),
    (
        "pure jax adapter",
        lambda: PureJaxAdapter(
            ExternalAdapterConfig(stochastic=False, stream_name=None),
            lambda d: {**d, "image": d["image"] * 2},
        ),
        IMAGE_LABEL,
    ),
    (
        "selector over two stochastic children",
        lambda: SelectorOperator(
            SelectorOperatorConfig(), operators=[brightness(True), noise()], rngs=rngs()
        ),
        IMAGE_LABEL,
    ),
    (
        "probabilistic p=0.5",
        lambda: ProbabilisticOperator(
            ProbabilisticOperatorConfig(probability=0.5), operator=noise(), rngs=rngs()
        ),
        IMAGE_LABEL,
    ),
    (
        "probabilistic p=0",
        lambda: ProbabilisticOperator(
            ProbabilisticOperatorConfig(probability=0.0), operator=brightness(False), rngs=rngs()
        ),
        IMAGE_LABEL,
    ),
    (
        "probabilistic p=1 over a deterministic child",
        lambda: always_on(brightness(False)),
        IMAGE_LABEL,
    ),
    ("probabilistic p=1 over a stochastic child", lambda: always_on(noise()), IMAGE_LABEL),
    (
        "probabilistic p=1 nested in another p=1 wrapper",
        lambda: always_on(always_on(noise())),
        IMAGE_LABEL,
    ),
    (
        "composite whose only stochastic descendant is behind a p=1 wrapper",
        lambda: CompositeOperatorModule(
            CompositeOperatorConfig(
                strategy=CompositionStrategy.SEQUENTIAL,
            ),
            operators=[brightness(False), always_on(noise())],
        ),
        IMAGE_LABEL,
    ),
    (
        "deterministic external adapter inside a stochastic composite",
        lambda: CompositeOperatorModule(
            CompositeOperatorConfig(
                strategy=CompositionStrategy.SEQUENTIAL,
            ),
            operators=[
                ExternalLibraryAdapter(
                    ExternalAdapterConfig(stochastic=False, stream_name=None), external_scale
                ),
                noise(),
            ],
        ),
        IMAGE_LABEL,
    ),
    ("first of two stochastic operators from one Rngs", lambda: shared_rngs_pair(0), IMAGE_LABEL),
    ("second of two stochastic operators from one Rngs", lambda: shared_rngs_pair(1), IMAGE_LABEL),
    ("operator built after a p=1 wrapper from one Rngs", operator_after_wrapper, IMAGE_LABEL),
    ("composite SEQUENTIAL", lambda: composite(CompositionStrategy.SEQUENTIAL), IMAGE_LABEL),
    (
        "composite DYNAMIC_SEQUENTIAL",
        lambda: composite(CompositionStrategy.DYNAMIC_SEQUENTIAL),
        IMAGE_LABEL,
    ),
    (
        "composite CONDITIONAL_SEQUENTIAL",
        lambda: composite(
            CompositionStrategy.CONDITIONAL_SEQUENTIAL, conditions=[bright_mean, bright_mean]
        ),
        IMAGE_LABEL,
    ),
    (
        "composite PARALLEL mean",
        lambda: composite(CompositionStrategy.PARALLEL, merge_strategy="mean"),
        IMAGE_ONLY,
    ),
    (
        "composite PARALLEL dict",
        lambda: composite(CompositionStrategy.PARALLEL, merge_strategy="dict"),
        IMAGE_LABEL,
    ),
    (
        "composite WEIGHTED_PARALLEL static",
        lambda: composite(CompositionStrategy.WEIGHTED_PARALLEL, weights=[0.7, 0.3]),
        IMAGE_LABEL,
    ),
    (
        "composite WEIGHTED_PARALLEL learnable",
        lambda: composite(
            CompositionStrategy.WEIGHTED_PARALLEL, weights=[0.7, 0.3], learnable_weights=True
        ),
        IMAGE_LABEL,
    ),
    (
        "composite WEIGHTED_PARALLEL weight_key",
        lambda: composite(CompositionStrategy.WEIGHTED_PARALLEL, weight_key="op_weights"),
        {**IMAGE_LABEL, "op_weights": jnp.full((BATCH, 2), 0.5, dtype=jnp.float32)},
    ),
    (
        "composite CONDITIONAL_PARALLEL sum",
        lambda: composite(
            CompositionStrategy.CONDITIONAL_PARALLEL,
            conditions=[bright_mean, bright_mean],
            merge_strategy="sum",
        ),
        IMAGE_ONLY,
    ),
    ("composite ENSEMBLE_MEAN", lambda: composite(CompositionStrategy.ENSEMBLE_MEAN), IMAGE_ONLY),
    ("composite ENSEMBLE_SUM", lambda: composite(CompositionStrategy.ENSEMBLE_SUM), IMAGE_ONLY),
    ("composite ENSEMBLE_MAX", lambda: composite(CompositionStrategy.ENSEMBLE_MAX), IMAGE_ONLY),
    ("composite ENSEMBLE_MIN", lambda: composite(CompositionStrategy.ENSEMBLE_MIN), IMAGE_ONLY),
    (
        "composite BRANCHING",
        lambda: composite(
            CompositionStrategy.BRANCHING, router=lambda d: bright_mean(d).astype(jnp.int32)
        ),
        IMAGE_LABEL,
    ),
    (
        "modality subclass writing target_key, deterministic",
        lambda: ShiftToTarget(ModalityOperatorConfig(field_key="image", target_key="shifted")),
        IMAGE_LABEL,
    ),
    (
        "modality subclass writing target_key, stochastic",
        lambda: ShiftToTarget(
            ModalityOperatorConfig(
                field_key="image", target_key="shifted", **stochastic_kwargs(True)
            ),
            rngs=rngs(),
        ),
        IMAGE_LABEL,
    ),
    (
        "cross-modal subclass adding a field",
        lambda: Fuse(
            CrossModalOperatorConfig(input_fields=["image", "label"], output_fields=["fused"])
        ),
        IMAGE_LABEL,
    ),
    ("loudness", lambda: LoudnessOperator(LoudnessConfig(n_fft=512)), AUDIO),
]


def entries_for(name: str, outputs: Any) -> dict[str, np.ndarray]:
    """Return one array per leaf of ``outputs``, keyed by the case name and the leaf's path."""
    leaves = jax.tree_util.tree_flatten_with_path(outputs)[0]
    return {f"{name}{jax.tree_util.keystr(path)}": np.asarray(leaf) for path, leaf in leaves}


def operator_entries() -> dict[str, np.ndarray]:
    """Return the recorded outputs of every operator case."""
    recorded: dict[str, np.ndarray] = {}
    for name, build, data in CASES:
        operator = build()
        out = operator(name_records(batch_ops.from_arrays(data), INDICES, EPOCH))
        out_data = out.data
        recorded.update(entries_for(name, out_data))
        print(f"  recorded {name}")
    return recorded


def pipeline_entries() -> dict[str, np.ndarray]:
    """Return two epochs of a shuffled pipeline, batch by batch."""
    values = jnp.linspace(0.0, 1.0, PIPELINE_RECORDS * 8, dtype=jnp.float32).reshape(
        PIPELINE_RECORDS, 8
    )
    source = MemorySource(
        MemorySourceConfig(), data={"value": np.asarray(values), "id": np.arange(PIPELINE_RECORDS)}
    )
    stage = ElementOperator(
        ElementOperatorConfig(stochastic=True, stream_name="jitter"),
        fn=lambda element, key: element.update_data(
            {
                "value": element.data["value"]
                + 0.1
                * jax.random.normal(
                    key, element.data["value"].shape, dtype=element.data["value"].dtype
                )
            }
        ),
        rngs=nnx.Rngs(0, jitter=2),
    )
    pipeline = Pipeline(
        source=source, stages=[stage], batch_size=PIPELINE_BATCH, rngs=nnx.Rngs(0), shuffle=True
    )

    recorded: dict[str, np.ndarray] = {}
    for epoch in range(2):
        for index, batch in enumerate(iter(pipeline)):
            recorded.update(entries_for(f"pipeline epoch {epoch} batch {index}", batch.data))
        pipeline.reset()
        print(f"  recorded pipeline epoch {epoch}")
    return recorded


def main() -> None:
    """Record every entry and write the fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="path of the .npz to write")
    parser.add_argument(
        "--expect-root",
        type=pathlib.Path,
        required=True,
        help="the tree datarax must be imported from, so a revision is recorded on purpose",
    )
    arguments = parser.parse_args()

    imported = pathlib.Path(datarax.__file__).resolve()
    expected = arguments.expect_root.resolve()
    if not imported.is_relative_to(expected):
        raise SystemExit(f"datarax imported from {imported}, which is not under {expected}")
    print(f"datarax imported from {imported}")

    recorded = operator_entries()
    recorded.update(pipeline_entries())
    recorded["case names"] = np.array([name for name, _, _ in CASES])

    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    # The archive writer declares a named `allow_pickle` parameter, so a type checker reads
    # arbitrary entry names as that argument. The names are the fixture's keys and carry
    # spaces and brackets, so they cannot be passed any other way.
    np.savez_compressed(arguments.out, **recorded)  # type: ignore[reportArgumentType]
    size_kb = arguments.out.stat().st_size / 1024
    print(f"wrote {len(recorded)} entries to {arguments.out} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
