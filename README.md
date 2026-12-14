# Datarax: Differentiable Data Pipelines for JAX

[![CI](https://github.com/avitai/datarax/actions/workflows/ci.yml/badge.svg)](https://github.com/avitai/datarax/actions/workflows/ci.yml)
[![Build](https://github.com/avitai/datarax/actions/workflows/build-verification.yml/badge.svg)](https://github.com/avitai/datarax/actions/workflows/build-verification.yml)
[![Summary](https://github.com/avitai/datarax/actions/workflows/summary.yml/badge.svg)](https://github.com/avitai/datarax/actions/workflows/summary.yml)

[![Project Status: Active](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)

[Documentation](https://datarax.readthedocs.io/en/latest/) - [Issues](https://github.com/avitai/datarax/issues)

---

> **Research preview.** The API will change while we iterate toward v1.0, so pin a version if you
> need stability, and do not put this in production yet. Throughput is still being tuned; the
> design is settled and the numbers are not.
>
> This is public this early on purpose. Issues, questions and pull requests genuinely steer
> what gets built next, and a star tells us which layer to push on.

---

**Datarax** (*Data + Array/JAX*) is an extensible data pipeline framework built for JAX-based machine learning workflows. It uses JAX's JIT compilation, automatic differentiation, and hardware acceleration to build data loading, preprocessing, and augmentation pipelines that run on CPUs, GPUs, and TPUs.

## Key Features

- **JAX-Native Design:** All core components built on JAX's functional paradigm with Flax NNX module system for state management
- **High Performance:** JIT-compiled pipelines via XLA, profiled and roofline-analysed through calibrax
- **DAG Pipelines:** Graph-based construction via `Pipeline.from_dag` with branching, parallel execution, field routing (`SplitField`), and iteration-boundary caching (`CachingIterator`)
- **Scalability:** Batches placed on a data mesh over several devices, in one process or one process per GPU: every process runs the same pipeline and reads its rows of each global batch
- **Determinism:** Reproducible pipelines by default using a keyed Feistel bijection over 64-bit record indices (O(1) memory), with resumable mid-epoch iteration for exact checkpoint/restore and leakage-safe chronological splitting (`temporal_split`)
- **Extensibility:** Custom data sources (including TensorFlow-free CRC32C-checked TFRecord readers: `iter_tfrecord_records`, `record_index`, `payload`), operators (including deterministic reversible `StandardizeOperator`), and augmentation strategies via composable NNX modules
- **Benchmarking Suite:** Comparative benchmarks against 14+ frameworks with calibrax-powered analysis and regression checks
- **Ecosystem Integration:** Works with Flax, Optax, Orbax, Grain, HuggingFace Datasets, and TensorFlow Datasets

## Why Datarax?

JAX has mature libraries for models (Flax), optimizers (Optax), checkpointing (Orbax), and deterministic host-side input loading (Grain, which Datarax builds on as a runtime dependency). Datarax complements that stack with a Flax NNX-native pipeline layer where sources, operators, batchers, and samplers are NNX modules that hold learnable state and participate directly in JAX transforms (`jit`, `vmap`, `grad`) alongside Orbax checkpointing. The framework is under active development with ongoing performance optimization - the architecture is functional, while throughput and API surface continue to be refined.

### JAX-Native from the Ground Up

Every component - sources, operators, batchers, samplers, sharders - is a Flax NNX module. Pipeline state is managed through NNX's variable system, which means operators can hold learnable parameters, be serialized with Orbax, and participate in JAX transformations (`jit`, `vmap`, `grad`) without special handling.

### Differentiable Data Pipelines

Because operators are NNX modules, gradients flow through them to their inputs and to their own
parameters: every operator family's gradient is checked against finite differences
(`tests/operators/test_gradients.py`). The exceptions are stated: a Poisson noise draw is an integer
count and passes no gradient to its input. This enables approaches that are not possible with
standard data loaders:

- [Gradient-based augmentation search](https://github.com/avitai/datarax/blob/main/examples/advanced/differentiable/01_dada_learned_augmentation_guide.py) - replacing RL-based methods like AutoAugment with direct optimization
- [Task-optimized preprocessing](https://github.com/avitai/datarax/blob/main/examples/advanced/differentiable/02_learned_isp_guide.py) - backpropagating task loss through every processing stage
- [Differentiable audio synthesis](https://github.com/avitai/datarax/blob/main/examples/advanced/differentiable/03_ddsp_audio_synthesis_guide.py) - extending the same pattern to non-vision domains

See the [differentiable pipeline examples](https://github.com/avitai/datarax/tree/main/docs/examples/advanced/differentiable) for details.

### DAG Execution Model

Pipelines are directed acyclic graphs, not linear chains. `Pipeline(stages=[...])` covers the sequential case; `Pipeline.from_dag(...)` builds arbitrary graphs whose nodes are NNX modules, with composition strategies (sequential, parallel, branching, merging, ensemble) handling multi-path logic. Structural nodes cover field routing (`SplitField`), while `CachingIterator` memoizes at the iteration boundary.

### Deterministic Reproducibility

Shuffling uses a keyed cycle-walking Feistel bijection (the 24-round VariablePhilox unbalanced Feistel network of Mitchell et al., 2022, with Black and Rogaway, 2002 cycle-walking), which maps any position of an epoch of up to 2^63 records to its record in O(1) memory without materializing the index array. Stochastic operators are keyed on global record positions, so each record augments identically regardless of batch size, shuffle order, or host count. `for batch in pipeline` reads each batch on host threads and places it on the device as the loop takes it, and the pipeline's `get_state()`/`set_state()` hold where iteration stands, so a checkpoint taken inside a training loop resumes the exact remaining stream, whatever the threads had read ahead.

### Built-in Competitive Benchmarking

The benchmarking suite profiles datarax against 14 peer frameworks (Grain, tf.data, PyTorch DataLoader, DALI, Ray Data, and others) across 37 standardized scenarios. Results are converted to calibrax runs for direction-aware metrics, regression checks, and W&B export. This benchmark-driven loop is how datarax tracks progress toward competitive throughput - current results and optimization status are tracked in the [benchmarking documentation](https://github.com/avitai/datarax/blob/main/docs/benchmarks/index.md).

## Installation

```bash
# Basic installation
uv pip install datarax

# With data loading support (HuggingFace, TFDS, audio/image libs)
uv pip install "datarax[data]"

# Also decode TFDS images with OpenCV, which releases the GIL (docs/getting_started/installation.md)
uv pip install "datarax[data,images]"

# With GPU support (CUDA 12)
uv pip install "datarax[cuda12]"

# Full development installation
uv pip install "datarax[all]"
```

### macOS / Apple Silicon

```bash
# macOS CPU mode (recommended)
uv pip install "datarax[all-cpu]"
JAX_PLATFORMS=cpu python your_script.py

# Metal GPU acceleration (experimental, M1/M2/M3+)
uv pip install jax-metal
JAX_PLATFORMS=metal python your_script.py
```

> **Note:** Metal GPU acceleration is community-tested. CI runs on macOS with CPU only.

## Quick Start

```python
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from datarax import Element, Pipeline
from datarax.operators import (
    ElementOperator, ElementOperatorConfig, ProbabilisticOperator, ProbabilisticOperatorConfig,
)
from datarax.operators.modality.image import FlipOperator, FlipOperatorConfig
from datarax.sources import MemorySource, MemorySourceConfig


def normalize(element: Element, key: jax.Array | None = None) -> Element:
    return element.update_data({"image": element.data["image"] / 255.0})


# Create in-memory data source
data = {
    "image": np.random.randint(0, 255, (1000, 28, 28, 1)).astype(np.float32),
    "label": np.random.randint(0, 10, (1000,)).astype(np.int32),
}
source = MemorySource(MemorySourceConfig(), data=data)

# Build pipeline with DAG-based API
normalizer = ElementOperator(
    ElementOperatorConfig(stochastic=False), fn=normalize, rngs=nnx.Rngs(0),
)
# Each record is flipped left to right with probability 0.5, decided from its own key
augmenter = ProbabilisticOperator(
    ProbabilisticOperatorConfig(probability=0.5),
    operator=FlipOperator(FlipOperatorConfig(field_key="image")),
    rngs=nnx.Rngs(augment=42),
)

pipeline = (
    Pipeline(source=source, stages=[normalizer, augmenter], batch_size=32, rngs=nnx.Rngs(0))
)

# Process batches
for i, batch in enumerate(pipeline):
    if i >= 3:
        break
    print(f"Batch {i}: images {batch['image'].shape}, labels {batch['label'].shape}")
```

### Advanced: Branching and Parallel DAGs

```python

# Define additional operators
def invert(element: Element, key=None) -> Element:
    return element.update_data({"image": 1.0 - element.data["image"]})

inverter = ElementOperator(
    ElementOperatorConfig(stochastic=False), fn=invert, rngs=nnx.Rngs(0),
)

# Build a branching DAG:
# - augment and normalize each consume the source independently
# - merge takes both outputs and averages them
class Merge(nnx.Module):
    def __call__(self, augmented, clean):
        return augmented.replace(data={
            "image": (augmented["image"] + clean["image"]) / 2,
            "label": clean["label"],
        })

complex_pipeline = Pipeline.from_dag(
    source=source,
    nodes={"augment": augmenter, "normalize": normalizer, "merge": Merge()},
    edges={"augment": [], "normalize": [], "merge": ["augment", "normalize"]},
    sink="merge",
    batch_size=32,
    rngs=nnx.Rngs(0),
)
```

## Architecture

```text
src/datarax/
  core/         # Base modules: DataSourceModule, OperatorModule, Element, Batcher, Sampler
  pipeline/     # Pipeline (nnx.Module): linear stages and Pipeline.from_dag for branching
  sources/      # MemorySource, TFDS (eager/streaming), HuggingFace (eager/streaming), ArrayRecord, TFRecord (CRC32C reader), MixDataSourcesNode, StreamingDiskSource
  operators/    # ElementOperator, MapOperator, StandardizeOperator, CompositeOperator, modality-specific (image, audio)
    strategies/ # Sequential, Parallel, Branching, Ensemble, Merging composition strategies
  samplers/     # Sequential, Shuffle (Feistel cipher), Range, EpochAware, SlidingWindow, BufferSampler, temporal_split
  batching/     # DefaultBatcher with buffer state management
  checkpoint/   # IteratorCheckpoint over substrax's Orbax checkpoint store
  monitoring/   # MetricsCollector, callbacks, reporters (console/file)
  performance/  # Goodput tracking, host/device synchronization
  control/      # Prefetcher for asynchronous data loading
  config/       # TOML-based configuration system with schema validation
  cli/          # datarax CLI entry point
  utils/        # PyTree utilities, external integration helpers
```

## Benchmarking

Datarax includes a benchmarking suite for comparison against 14 data loading frameworks across 37 workload scenarios (vision, NLP, tabular, multimodal, distributed).

```bash
# Install benchmark dependencies (adds PyTorch, DALI, Ray, etc.)
uv sync --extra benchmark

# Optional: include W&B benchmark export support (installs calibrax[wandb])
uv sync --extra benchmark --extra wandb

# Run benchmarks locally
uv run python -m benchmarks.runners.full_runner --platform cpu --repetitions 5

# Run on cloud (SkyPilot)
sky launch benchmarks/sky/gpu-benchmark.yaml --env WANDB_API_KEY=$WANDB_API_KEY
```

Benchmark results are exported to W&B with charts, gap analysis, stability reports, and raw result artifacts. See [Benchmarking Guide](https://github.com/avitai/datarax/blob/main/docs/benchmarks/index.md) for methodology and cloud deployment.

## Development Setup

Datarax uses `uv` as its package manager:

```bash
# Clone and setup
git clone https://github.com/avitai/datarax.git
cd datarax

# Automatic setup
./setup.sh && source activate.sh

# Or manual install
uv sync --extra dev
```

### Running Tests

```bash
# CPU-only (most stable)
JAX_PLATFORMS=cpu uv run pytest

# Include benchmark test suite in the same run
JAX_PLATFORMS=cpu uv run pytest --all-suites

# Specific module
JAX_PLATFORMS=cpu uv run pytest tests/sources/test_memory_source_module.py
```

### Docker

```bash
# Build and run
docker build -t datarax:latest .
docker run --rm --gpus all datarax:latest python -c "import datarax, jax; print(jax.devices())"

# Benchmark images
docker build -f benchmarks/docker/Dockerfile.gpu -t datarax-bench:gpu .
```

See [Docker Guide](https://github.com/avitai/datarax/blob/main/docs/contributing/docker.md) for full details.

## Documentation

- [Installation Guide](https://github.com/avitai/datarax/blob/main/docs/getting_started/installation.md)
- [Quick Start](https://github.com/avitai/datarax/blob/main/docs/getting_started/quick_start.md)
- [Core Concepts](https://github.com/avitai/datarax/blob/main/docs/getting_started/core_concepts.md)
- [User Guide](https://github.com/avitai/datarax/tree/main/docs/user_guide)
- [API Reference](https://github.com/avitai/datarax/blob/main/docs/api_reference/index.md)
- [Examples](https://github.com/avitai/datarax/blob/main/docs/examples/overview.md)
- [Benchmarking](https://github.com/avitai/datarax/blob/main/docs/benchmarks/index.md)
- [Contributing](https://github.com/avitai/datarax/blob/main/docs/contributing/contributing_guide.md)
- [Releasing](https://github.com/avitai/datarax/blob/main/RELEASING.md)
- [Docker](https://github.com/avitai/datarax/blob/main/docs/contributing/docker.md)

## License

Datarax is licensed under the [MIT License](https://github.com/avitai/datarax/blob/main/LICENSE).
