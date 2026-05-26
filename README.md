# CUDA GPU Stress Test

Small CUDA/cuBLAS stress tester. It launches one host thread per selected GPU,
allocates large matrices on each device, fills most available GPU memory, and
repeatedly runs SGEMM.

## Build

```bash
make
```

Requirements:

- NVIDIA driver visible through `nvidia-smi`
- CUDA toolkit with `nvcc`
- cuBLAS development library
- `make`

## Run

Run all GPUs for the default 2 hours:

```bash
./run_all_gpus.sh
```

Run all GPUs for 10 minutes:

```bash
./run_all_gpus.sh 600
```

Run selected GPUs:

```bash
./gpu_stress --seconds 600 --gpus 0,1
```

Tune matrix size manually:

```bash
./gpu_stress --seconds 600 --gpus all --matrix-size 8192
```

By default, the program targets 98% of free GPU memory on each selected device,
while still keeping a 1024 MiB safety reserve. It uses part of that budget for
SGEMM matrices and fills the rest with touched CUDA buffers so `nvidia-smi`
shows high memory occupancy while cuBLAS keeps the GPU busy.

The allocator is defensive: if matrix allocation fails, auto mode backs off to
smaller matrices instead of crashing; memory filler allocation is chunked and
stops before the reserve is consumed.

Useful knobs:

```bash
./gpu_stress --seconds 7200 --gpus all --memory-fraction 0.98
./gpu_stress --seconds 7200 --gpus all --compute-fraction 0.40
./gpu_stress --seconds 7200 --gpus all --reserve-memory-mib 2048
./gpu_stress --seconds 7200 --gpus all --no-fill-memory
```

- `--memory-fraction`: fraction of currently free memory to allocate, default
  `0.98`, max `0.99`.
- `--compute-fraction`: fraction of the allocation budget used for the three
  SGEMM matrices, default `0.30`.
- `--max-auto-matrix-size`: cap for auto-selected matrix size, default `24576`.
  Pass `0` to remove the cap.
- `--reserve-memory-mib`: minimum free memory to leave on each GPU, default
  `1024`.

## Deploy

Deploy and build on one or more SSH targets:

```bash
./deploy.sh user@host
./deploy.sh user@host-a user@host-b
REMOTE_DIR=~/tools/gpu-stress-cuda ./deploy.sh user@host
```

The deployment script copies only source files and builds on the remote host.
