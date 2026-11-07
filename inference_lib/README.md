# Efficient MatGPTQ Inference Kernel 

We additionally provide a **custom CUDA kernel** optimized for **low-batch matrix-matrix multiplication latency** with support for **nested 2-8 bit quantization**. The implementation targets **Ampere GPUs** and can be extended to Hopper (similar in spirit to how Marlin $\rightarrow$ Machete evolved).

The kernel performs **on-the-fly dequantization** of weights:

* Quantized weights: $W_Q$
* Dequantized weights: $W_D$ 
* Input activations: $X$ (FP16)
* Accumulator: FP32

The computation performed is:

$$
\mathbf{Y} = \mathbf{X} W_D,
$$

but for improved TensorCore utilization in the low-batch regime we execute:

$$
\mathbf{Y} = \left( W_D^T \mathbf{X}^T \right)^T.
$$

This layout deviates slightly from the `torch.nn.Linear` convention, enabling more efficient TensorCore scheduling when the batch dimension is small.

## Installation

Use only the existing Conda environment `matgptq`; if it is missing, report it
instead of falling back to another environment. From the repository root:

```bash
conda activate /mnt/raid/tzj/anaconda3/envs/matgptq
python -c "import sys; print(sys.executable)"
```

Install/build dependencies only with this environment's `python -m pip`, and
keep builds/caches under `/mnt/raid/tzj`. See the root `environment.yml` for the
kernel-test dependencies. The original `setup.py` targets SM86 and rejects SM80;
for A100, use an isolated SM80 build with unchanged kernel sources and record
the architecture flags. Setting `TORCH_CUDA_ARCH_LIST` alone does not override
the hardcoded upstream `-gencode` flag.

## Opt-in Tensor Core V3

V3 is a separate kernel selected by **bit 3** (`1 << 3`) of `feature_flag`.
For an existing `MatGPTQLinear` instance, enable it without repacking:

```python
module.flag |= 1 << 3
y = module(x)
```

V3 takes precedence over V2's bit 2 when both are set. V1, V2 and the default
selection remain unchanged; batch sizes **1, 2 and 4** still use the SIMT path,
including when the V3 bit is set. Keep the existing V2 supported/aligned shapes
for the Tensor Core path (in particular, the batch dimension must be a multiple
of 8); V3 does not add arbitrary-dimension tail support.

The change is limited to a two-stage activation/group-scale pipeline that
overlaps loading the next stage with current-stage computation. It does not
change quantization, weight packing, the output tile, or add weight prefetching.

## Opt-in Tensor Core V4 (C02)

The validated C02 schedule is now the single `gptq_matryoshkaV4` implementation
in `matgptq_cuda/csrc/matgptq_gemm.cu`; C02 is not a separate operator. Rebuild
the extension from the current sources before enabling V4: an older installed
binary may not implement its selector.

Select V4 with **bit 4** (`1 << 4`) of `feature_flag`, without repacking:

```python
module.flag |= 1 << 4
y = module(x)
```

V4 takes precedence over V3 and V2 when selector bits are combined. V1, V2, V3
and the default selection remain unchanged; batch sizes **1, 2 and 4** still
use the original SIMT path. V4 retains the existing supported/aligned shapes.

V4 keeps the two activation/group-scale shared-memory buffers and adds
current/next packed-weight registers. The C02 schedule issues next-weight loads
after the current first dequantization/scale/LDSM fragment is ready and before
the current four MMA instructions. Scaling arithmetic, accumulation order,
weight packing and the output tile are unchanged.


## Running Tests

To verify correctness of the kernel, run:

```bash
python test_matgptq_matmul.py
```

This should validate the kernel for float16 and bfloat16, all supported bitwidths (2, 3, 4, 6, 8) for a variety of input dimensions.

For V3, make a build of the current sources importable (use an isolated SM80
build on A100), check occupancy on the explicitly selected GPU, then run from
the repository root in the `matgptq` environment:

```bash
: "${GPU_UUID:?Set the selected physical GPU UUID}"
: "${TEST_OUT:?Choose a new test directory under /mnt/raid/tzj}"
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
  /mnt/raid/tzj/anaconda3/envs/matgptq/bin/python -B -m pytest \
  inference_lib/test_matgptq_v3.py --import-mode=importlib -q \
  -p no:cacheprovider --basetemp "$TEST_OUT/pytest"
```

These operator-only tests compare V3 with V2 and an independent FP64 reference,
including pipeline boundaries, combined selector flags and unchanged small-batch
SIMT behavior. Confirm the `gptq_matryoshkaV3` symbol separately with a profiler:
numerical agreement alone cannot prove that the intended kernel was dispatched.

For V4, use the rebuilt extension and the same GPU/environment precautions,
then run from the repository root:

```bash
: "${GPU_UUID:?Set the selected physical GPU UUID}"
: "${TEST_OUT:?Choose a new test directory under /mnt/raid/tzj}"
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
  /mnt/raid/tzj/anaconda3/envs/matgptq/bin/python -B -m pytest \
  inference_lib/test_matgptq_v4.py --import-mode=importlib -q \
  -p no:cacheprovider --basetemp "$TEST_OUT/pytest-v4"
```

The V4 tests reuse the V3 reference/validation helpers, compare V4 with V3 and
the independent FP64 reference, and cover pipeline tails, stage-specific
fingerprints, combined selectors and unchanged small-batch SIMT behavior.
Confirm the `gptq_matryoshkaV4` symbol separately when profiling.

## Running Benchmarks

### Kernel Benchmark

To measure throughput of the kernels as reported use:

```bash
python bench_matgptq_matmul.py --n_out_features 2048 --n_in_features 2048
python bench_matgptq_matmul.py --n_out_features 4096 --n_in_features 4096
python bench_matgptq_matmul.py --n_out_features 8192 --n_in_features 8192
python bench_matgptq_matmul.py --n_out_features 16384 --n_in_features 16384
```

The results can be seen below:

<div class="row"><center>
  <div class="column">
    <img src="assets/gpu_benchmark_2k.svg" alt="Speed-Up 2048x2048" style="width:45%">
    <img src="assets/gpu_benchmark_4k.svg" alt="Speed-Up 4096x4096" style="width:45%">
  </div>
 </center>
</div>
</br>
<div class="row"><center>
  <div class="column">
    <img src="assets/gpu_benchmark_8k.svg" alt="Speed-Up 8192x8192" style="width:45%">
    <img src="assets/gpu_benchmark_16k.svg" alt="Speed-Up 16384x16384" style="width:45%">
  </div>
  <em>Benchmark results comparison across muliple matrix dimensions with torch.matmul as the baseline. Our kernels achieve speedups between 3x and 5.6x in the memory-bound regime.</em>
 </center>
</div>

### Matched-input CUTLASS benchmarks

`bench_cutlass_matgptq.py` provides one entrypoint with three subcommands.
They share GPU/environment checks, timing, FP16 tile tuning and result writing;
the original MatGPTQ kernel, packing and Triton benchmark are unchanged.

| Subcommand | Comparison | Default workload |
|---|---|---|
| `dense` | MatGPTQ vs pre-dequantized CUTLASS/PyTorch FP16 | M={1,8,32}, K={1024,2048,4096,8192,16384}, N=4096; weight bits={2,3,4,6,8} |
| `int4` | MatGPTQ W4A16, PyTorch FP16, CUTLASS FP16 and W4A4; optional fused W4A16 with `--include-w4a16` | Same M/K/N sweep, signed integer inputs/weights in [-8,7] |
| `serial-batch` | All five methods, one same-stream 2D GEMM per problem | M=512, K=N=4096, batch_count={1,8,32} |

Here `A[M,K] @ W[N,K].T -> Y[M,N]`; the single-GEMM result field `batch`
means M, not the independent `batch_count` used by `serial-batch`.
Group size is 128. Integer-valued synthetic inputs permit matched numerical
comparisons; they do **not** measure real activation-quantization quality.

#### Setup and execution

Run from the repository root in the existing `matgptq` environment. MatGPTQ
must already be installed for the selected GPU. Each CUTLASS precision is
built separately on first explicit load, using CUDA 12.8 and the pinned
`3rdparty/cutlass` submodule; caches and artifacts stay under `/mnt/raid/tzj`.
Importing the benchmark or loader does not import Torch or initialize CUDA.

```bash
conda activate /mnt/raid/tzj/anaconda3/envs/matgptq
: "${GPU_INDEX:?Select a physical GPU explicitly}"
: "${BENCH_OUT:?Choose a new output directory under /mnt/raid/tzj}"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=uuid --format=csv,noheader)"
export CUDA_HOME=/usr/local/cuda-12.8
export PYTHONDONTWRITEBYTECODE=1

python -m pytest inference_lib/test_bench_cutlass_utils.py inference_lib/test_cutlass_matmul.py \
  --import-mode=importlib -q -p no:cacheprovider --basetemp "$BENCH_OUT/pytest"
python -m inference_lib.bench_cutlass_matgptq dense \
  --gpu-index "$GPU_INDEX" --output-dir "$BENCH_OUT" --smoke
python -m inference_lib.bench_cutlass_matgptq int4 \
  --gpu-index "$GPU_INDEX" --output-dir "$BENCH_OUT" --include-w4a16 --smoke
python -m inference_lib.bench_cutlass_matgptq serial-batch \
  --gpu-index "$GPU_INDEX" --output-dir "$BENCH_OUT" --smoke
```

Remove `--smoke` for the default workloads; use each subcommand's `--help`
for timing options. Dense/INT4 smoke uses M={1,8,32}, K=1024, N=128;
serial-batch smoke uses M=16, K=1024, N=128 and batch_count={1,2}.
The serial workload also accepts `--batch-counts`, `--m`, `--k`, `--n`, and
`--weight-mode independent|shared`. Independent mode allocates separate weight
bundles; shared mode reuses one bundle while keeping activations independent.

Use `python -m ...`, not a script path, to avoid the unbuilt source package
shadowing the installed MatGPTQ extension. Existing result files are never
overwritten. JSON/CSV/Markdown outputs retain the `*_cutlass_*`, `*_w4a4_*`,
`*_five_backends_*` and `*_serial_batched_*` naming; dense runs also plot latency.
The former separate INT4 and batched entrypoints are replaced by these subcommands.

GPU process exclusion remains strict by default. For explicitly authorized
shared use, pass `--allow-resident-processes`; only PIDs present before CUDA
initialization are allowed. New foreign PIDs abort the benchmark. GPU tests
separately use `MATGPTQ_TEST_ALLOW_RESIDENT_PROCESSES=1` for the same opt-in.
Shared-device results are labeled; sampled low utilization is not proof of
exclusive measurements. CPU tests can run with `CUDA_VISIBLE_DEVICES=""`.

#### Backend contracts

`load_cutlass_backend(precision=...)` loads one independently compiled module;
all kernels use the current PyTorch CUDA stream.

| Precision | `matmul` arguments | Output and constraints |
|---|---|---|
| `fp16` (default) | `x[M,K], weight[N,K], tile_id` | FP16 output, FP32 accumulation; K/N multiples of 8, 16-byte-aligned pointers |
| `w4a4` | `packed_x[M,K/2], packed_weight[N,K/2]` | Raw INT32 accumulation/epilogue/output; logical K multiple of 32, N multiple of 4, 16-byte-aligned pointers |
| `w4a16` | `x[M,K], packed_weight[N,K/2], scales, group_size=128` | FP16 output, FP32 accumulation; positive M/N and even K, including tails and unaligned packed pointers |

All operands are contiguous, same-device CUDA tensors. FP16 inputs/scales use
`float16`; packed operands use `uint8`, with the even element in the low nibble
and odd element in the high nibble, signed two's-complement codes in [-8,7].
`cutlass_backend.pack_int4` prepares this format outside timing; it is not
MatGPTQ's bit-plane layout.

FP16 exposes eight SM80 tile candidates. W4A4 uses one fixed tile
(CTA 64x128x256, warp 32x64x256, MMA 16x8x64, three stages), without scales or
dequantization. Its output is checked exactly before any FP16 conversion;
tests include accumulators beyond FP16 range and FP32 exact-integer precision.

W4A16 is a **project-owned, untuned fused reference**, not an upstream tuned
mixed-input `device::Gemm`. Its fixed 16x64x32 CTA uses four warps and
single-buffer synchronous staging: decode/scale the current packed tile into
FP16 shared memory, then CUTLASS warp MMA. No full global FP16 weight expansion
is performed. Group sizes are -1/32/128; positive sizes must divide K.
Scales have shape `[N,K/group_size]`, or `[N,1]` for -1. Reconstruction rounds
`signed_code * scale` to FP16 **before** MMA; arbitrary zero points are unsupported.

For integer comparisons, MatGPTQ uses `q=w+8, scale=1/16, bits=4`, while fused
W4A16 uses unit scales, so both reconstruct the same logical weights. Native
tests additionally cover fractional activations and nonuniform scales.

#### Measurement scope

- Correctness precedes timing. Packing, transfer, dense dequantization, reference
  construction and tuning are excluded; fused dequantization remains inside GEMM.
- FP16 selection uses a separate short warm sweep: once per shape in dense/INT4,
  reused across dense bitwidths; once on the first matrix for serial-batch,
  reused across batch counts. This is not a library-wide optimum.
- `--cache-mode warm` amortizes CUDA Graph replay. `flushed` performs an untimed
  256 MiB sweep before a single-forward graph (a complete batch for serial-batch),
  not before each constituent GEMM. Event/replay overhead differs, so the gap
  between modes is not a pure cache-effect measurement. Warm replay does not
  imply all independent weight sets fit in L2.
- Serial-batch is a loop, not a native batched/grouped kernel, flattening or
  `torch.bmm`. `total_batch_us` covers all problems; `per_gemm_us` is division by
  batch_count, not independently measured latency.
- Nominal operations are `2*M*N*K` per GEMM, multiplied by batch_count for a
  serial batch. W4A4 reports integer TOP/s and writes INT32; floating backends
  report effective TFLOP/s and write FP16. Output traffic therefore differs.
- Reports retain raw samples, numerical validation, selected tiles, source/binary
  hashes, build flags and software/GPU metadata. Do not combine historical runs
  from different GPUs into a purported matched comparison.

### End-to-End Benchmarks

To run end-to-end benchmarks using the transformer library see `scripts/run_bench_e2e.sh` for an example. Use the respective model and adapt the slice bit-width as needed.

```bash
bash scripts/run_bench_e2e.sh
```

To evaluate vLLM throughput, we integrated `vllm_matgptq.py` into vLLM and run following benchmark commands. Adapt the bit-width (per config) and batch-size (`--max-num-seqs`) as needed:

```bash
vllm bench throughput \ 
    --model $MODEL_ID$ \ 
    --tokenizer $MODEL_ID$ \ 
    --num-prompts 128 \ 
    --max-num-seqs 1 \ 
    --input-len 32 \ 
    --random-input-len 32 \ 
    --output-len 128 \ 
    --random-output-len 128
```

To evaluate vLLM latency, we integrated `vllm_matgptq.py` into vLLM and run following benchmark commands. Adapt the bit-width (per config) and batch-size (`--batch-size`) as needed:

```bash
vllm bench throughput \ 
    --model $MODEL_ID$ \ 
    --tokenizer $MODEL_ID$ \ 
    --seed 0 \ 
    --batch-size 1 \ 
    --input-len 32 \ 
    --output-len 128
```

Results can be seen below:

<div class="row">
<center>
    <img src="assets/vllm_speedups.svg" alt="Speed-Up vLLM" style="width:100%">
    <em>End-to-end speedups in vLLM (Kwon et al., 2023) for Llama-3.1-8B-Instruct. Our kernels achieve speedups between 1.5x and 3.5x in the memory-bound regime. We evaluated on an RTX A6000 using Prompt/Decode 32/128</em>
</center>
</div>


## Deployment

For deployment, use the vLLM plugin below inside the same `matgptq` environment
(upstream tested with vllm>=0.14.0; more information
[here](https://docs.vllm.ai/en/latest/features/quantization/)). Do not create or
switch to another environment. Optional deployment dependencies are separate
from the standalone kernel benchmark dependencies:

```python
import vllm_matgptq
from vllm import LLM

llm = LLM(model="your-model", quantization="my_quant")
```

See `ìnference_demo_vllm.py` as an example on how to implement it. To run the model see `scripts/run_inference_vllm.sh` for an example.

```bash
bash scripts/run_inference_vllm.sh
```

### Transformers

Furthermore, we provide a integration in Transformers. See `ìnference_demo_transformers.py` as an example on how to implement it. To run the model via transformers library see `scripts/run_inference_transformers.sh` for an example.

```bash
bash scripts/run_inference_transformers.sh
```

