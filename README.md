# Distributed GPT-2: Data Parallel & Pipeline Parallel

PyTorch project demonstrating **multi-GPU data-parallel (DP)** training with `torch.distributed` and **pipeline parallelism (PP)** for a GPT-2–style model: layer partitioning, microbatch scheduling, and worker-based execution across devices.

## Features

- **Data parallel**: dataset sharding per rank, process group setup, gradient all-reduce / averaging, multi-process training entrypoint.
- **Pipeline parallel**: GPipe-style clock schedule, `Pipe` module with per-device worker threads, layer-wise splits via `_split_module`, GPT-2 decoder stack packaged for pipelined execution.

## Requirements

- Python 3.9+ recommended (match `requirements.txt`).
- **Multi-GPU** machine for training and CUDA tests (`pytest` markers `pp_*` need CUDA).

```bash
pip install -r requirements.txt
```

## Layout

| Path | Role |
|------|------|
| `data_parallel/dataset.py` | Sharded `DataLoader`, `Partition` / `DataPartitioner` |
| `project/run_data_parallel.py` | DP training driver, `setup`, `average_gradients`, multiprocessing launcher |
| `project/utils.py` | Training loop, collate, optional gradient hook |
| `pipeline/pipe.py` | `_clock_cycles`, `Pipe.forward` / `Pipe.compute` |
| `pipeline/partition.py` | `_split_module`, `WithDevice` |
| `pipeline/model_parallel.py` | GPT-2 pipeline packaging |
| `project/run_pipeline.py` | Model-parallel vs pipeline-parallel training modes |
| `scripts/run_benchmarks.py` | Timing / throughput logs and bar charts under `submit_figures/` |

## Quick start

**Data parallel** (example: 2 GPUs, adjust `world_size` / `batch_size`):

```bash
python project/run_data_parallel.py --world_size 2 --batch_size 128 --n_epochs 3
```

**Pipeline vs model parallel** (2 GPUs):

```bash
python project/run_pipeline.py --model_parallel_mode=model_parallel
python project/run_pipeline.py --model_parallel_mode=pipeline_parallel
```

**Benchmarks + plots**:

```bash
python scripts/run_benchmarks.py --mode student
```

## Tests

From repository root:

```bash
python -m pytest -l -v -k "dp_partition"
python -m pytest -l -v -k "dp_gradients"   # run DP gradient dump first; see test file
python -m pytest -l -v -k "pp_split_schedule or pp_pipe_forward"  # requires CUDA
```

## Packaging

```bash
bash scripts/package_source.sh
```

Produces a timestamped zip under `dist/`.

## Note

Implementation builds on standard distributed-training and pipeline-parallel patterns; starter structure was originally from an academic LLM-systems programming track, then extended and cleaned for public portfolio use.
