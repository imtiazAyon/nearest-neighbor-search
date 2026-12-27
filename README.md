# Nearest Neighbor Search: CPU vs GPU

Implements exact nearest-neighbor search using a batched linear scan under the Euclidean metric, with two backends for direct performance comparison:

- **`nn_search_cpu.py`** — vectorized NumPy implementation (CPU)
- **`nn_search_gpu.py`** — CuPy/CUDA implementation (GPU)

Supports the GloVe word embedding dataset and the UK pubs geospatial dataset. Shared data-loading logic lives in `data_loaders.py`.

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.8+ | Core language |
| NumPy | CPU vectorized distance computation |
| CuPy | GPU (CUDA) distance computation |
| pandas | Dataset loading |

## Algorithm

Both backends use the same batched linear scan:

1. Split the query matrix `Q` into batches of size `b`
2. For each batch, broadcast-compute pairwise Euclidean distances against the full dataset `X`
3. Return the index of the minimum-distance vector per query

Batching keeps peak memory usage bounded regardless of dataset size — critical for GPU where VRAM is limited.

## Prerequisites

**CPU version:**
```bash
pip install numpy pandas
```

**GPU version** (requires an NVIDIA GPU + CUDA toolkit):
```bash
# Adjust the cupy package to match your installed CUDA version
pip install cupy-cuda12x numpy pandas
```

## Usage

```bash
# CPU nearest neighbor search
python nn_search_cpu.py -d glove.6B.100d.txt -q queries.txt -b 100

# GPU nearest neighbor search
python nn_search_gpu.py -d glove.6B.100d.txt -q queries.txt -b 100

# With ground-truth labels for accuracy verification
python nn_search_cpu.py -d pubs.csv -q pubs_queries.txt -l pubs_labels.txt -b 50
```

### Arguments

| Flag | Description |
|---|---|
| `-d / --dataset` | Path to the dataset file (glove or pubs format) |
| `-q / --queries` | Path to the query vectors file |
| `-l / --labels` | (Optional) Ground-truth labels for accuracy verification |
| `-b / --batch-size` | Number of queries to process per batch |

### Output

```
Loading dataset (400000 vectors of length 100) took 3.1420s
Performing 1000 NN queries took 12.3456s
Number of erroneous queries: 0
```

The GPU version additionally reports host→GPU transfer time.
