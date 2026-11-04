# MatGPTQ repository requirements

## Required environment

- Use only the Conda environment named `matgptq` for this repository's Python,
  dependency installation, extension builds, tests, benchmarks, and analysis.
- On this machine its prefix is `/mnt/raid/tzj/anaconda3/envs/matgptq`.
- Before running Python, verify that this environment exists and that the selected
  interpreter belongs to this prefix. Prefer its absolute `bin/python` path or
  `conda run --prefix /mnt/raid/tzj/anaconda3/envs/matgptq`.
- If the environment is missing, stop and report that fact to the user. Do not
  fall back to `base`, `smoe`, another Conda environment, a venv, or system Python.
  Creating or recreating the environment requires an explicit user request.
- Install Python dependencies with this environment's `python -m pip`, never a
  bare `pip` that might resolve to another environment.
- The system Conda executable may manage this environment; system CUDA/compiler
  tools may build its extension. Do not borrow tools from another Conda env.
- Keep the environment, package/download caches, temporary builds, and benchmark
  artifacts under `/mnt/raid/tzj`, not on the space-constrained system disk.

## Source and GPU discipline

- Do not pull, change branches, or silently substitute a different MatGPTQ version.
- Do not change quantization, packing, or CUDA kernel code merely to benchmark it.
  Keep hardware-specific build adaptations separate and record their flags.
- Use only the GPU explicitly selected by the user. Bind `CUDA_VISIBLE_DEVICES`
  to that physical GPU's UUID; do not assume logical `cuda:0` is physical GPU 0.
- Check occupancy before a benchmark. Never terminate another user's GPU process.
- Validate correctness before timing; report absolute latency, shapes, dtype,
  group size, bitwidth, source commit, build target, software versions, and timing
  method. Distinguish repeated-weight/cache-warm results from cold-cache results.
- Keep setup/packing time separate from GEMM time. Do not infer speedups solely
  from bitwidth or claim that existing historical plots are fresh measurements.
- Do not commit changes unless requested.
