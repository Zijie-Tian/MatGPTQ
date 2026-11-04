#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cutlass/aligned_buffer.h>
#include <cutlass/gemm/warp/default_mma_tensor_op.h>
#include <cutlass/layout/tensor_op_multiplicand_sm75.h>
#include <cutlass/numeric_types.h>

#include <cstdint>
#include <limits>

namespace {

// Project-owned, deliberately conservative fused reference, not a tuned
// CUTLASS device::Gemm specialization. Each CTA stages only its current K tile:
// packed signed INT4 -> FP16 times group scale in shared -> CUTLASS warp HMMA.
// No dequantized full weight matrix, global scratch buffer, or split-K reduction.
constexpr int kBlockM = 16;
constexpr int kBlockN = 64;
constexpr int kBlockK = 32;
constexpr int kWarpN = 16;
constexpr int kThreads = 128;
using Element = cutlass::half_t;
using LayoutA = cutlass::layout::RowMajorTensorOpMultiplicandCrosswise<16, kBlockK>;
using LayoutB = cutlass::layout::ColumnMajorTensorOpMultiplicandCrosswise<16, kBlockK>;
using WarpMma = typename cutlass::gemm::warp::DefaultMmaTensorOp<
    cutlass::gemm::GemmShape<kBlockM, kWarpN, kBlockK>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    Element, LayoutA, Element, LayoutB, float, cutlass::layout::RowMajor>::Type;

template <int GroupSize>
__global__ void fused_w4a16(const Element* __restrict__ x,
                            const uint8_t* __restrict__ packed_weight,
                            const Element* __restrict__ scales,
                            Element* __restrict__ output,
                            int batch, int outputs, int inputs, int tiles_n) {
  __shared__ cutlass::AlignedBuffer<Element, kBlockM * kBlockK> shared_a;
  // Each warp has a separate 32x16 B tile with the same CUTLASS layout.
  __shared__ cutlass::AlignedBuffer<Element, kBlockN * kBlockK> shared_b;
  __shared__ cutlass::AlignedBuffer<float, kBlockM * kBlockN> shared_c;

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int64_t m_base = int64_t(blockIdx.x / tiles_n) * kBlockM;
  const int64_t n_base = int64_t(blockIdx.x % tiles_n) * kBlockN;
  const int groups = GroupSize == -1 ? 1 : inputs / GroupSize;
  const bool vectorized_weights = inputs % 8 == 0 &&
      reinterpret_cast<uintptr_t>(packed_weight) % alignof(uint32_t) == 0;
  const auto layout_a = LayoutA::packed({kBlockM, kBlockK});
  const auto layout_b = LayoutB::packed({kBlockK, kWarpN});
  WarpMma::FragmentC accumulator;
  accumulator.clear();
  WarpMma mma;

  for (int64_t k_base = 0; k_base < inputs; k_base += kBlockK) {
    // Activation rows and reduction tails are explicitly zero-padded.
    for (int index = tid; index < kBlockM * kBlockK; index += kThreads) {
      const int row = index / kBlockK;
      const int col = index % kBlockK;
      Element value(0.0f);
      if (m_base + row < batch && k_base + col < inputs) {
        value = x[(m_base + row) * inputs + k_base + col];
      }
      shared_a.data()[layout_a({row, col})] = value;
    }

    // Bounded staging fast path: one aligned word contains eight consecutive
    // signed nibbles. K%8 also aligns every packed row and makes a K-tail word
    // either fully valid or fully padded. Groups 32/128 never split a word.
    if (vectorized_weights) {
      const auto* words = reinterpret_cast<const uint32_t*>(packed_weight);
#pragma unroll
      for (int index = tid; index < kBlockN * (kBlockK / 8); index += kThreads) {
        const int col = index / (kBlockK / 8);
        const int inner = (index % (kBlockK / 8)) * 8;
        uint32_t word = 0;
        float scale = 0.0f;
        if (n_base + col < outputs && k_base + inner < inputs) {
          word = words[(n_base + col) * (inputs / 8) + (k_base + inner) / 8];
          const int64_t group = GroupSize == -1 ? 0 : (k_base + inner) / GroupSize;
          scale = float(scales[(n_base + col) * groups + group]);
        }
        Element* warp_b = shared_b.data() + (col / kWarpN) * kBlockK * kWarpN;
#pragma unroll
        for (int item = 0; item < 8; ++item) {
          const int nibble = int((word >> (4 * item)) & 15);
          const int value = (nibble ^ 8) - 8;
          // Preserve the scalar path's FP32 product and FP16 rounding; only
          // load granularity and scale reuse change, not dequantization math.
          warp_b[layout_b({inner + item, col % kWarpN})] = Element(float(value) * scale);
        }
      }
    } else {
      // General even-K/misaligned-pointer fallback: one byte per two weights.
      // Even K is in the low nibble; odd K is in the high nibble.
      for (int index = tid; index < kBlockN * (kBlockK / 2); index += kThreads) {
        const int col = index / (kBlockK / 2);
        const int inner = (index % (kBlockK / 2)) * 2;
        const int warp_column = col / kWarpN;
        const int local_column = col % kWarpN;
        Element low(0.0f), high(0.0f);
        if (n_base + col < outputs && k_base + inner < inputs) {
          const uint8_t packed = packed_weight[(n_base + col) * (inputs / 2) + (k_base + inner) / 2];
          const int low_unsigned = packed & 15;
          const int high_unsigned = packed >> 4;
          const int low_signed = low_unsigned >= 8 ? low_unsigned - 16 : low_unsigned;
          const int high_signed = high_unsigned >= 8 ? high_unsigned - 16 : high_unsigned;
          const int64_t group = GroupSize == -1 ? 0 : (k_base + inner) / GroupSize;
          const float scale = float(scales[(n_base + col) * groups + group]);
          low = Element(float(low_signed) * scale);
          high = Element(float(high_signed) * scale);
        }
        Element* warp_b = shared_b.data() + warp_column * kBlockK * kWarpN;
        warp_b[layout_b({inner, local_column})] = low;
        warp_b[layout_b({inner + 1, local_column})] = high;
      }
    }
    __syncthreads();

    // The iterators perform the shared-memory/fragment layout mapping used by
    // CUTLASS's SM80 warp unit tests. Each warp produces 16x16 output elements.
    WarpMma::IteratorA iterator_a({shared_a.data(), layout_a}, lane);
    WarpMma::IteratorB iterator_b(
        {shared_b.data() + warp * kBlockK * kWarpN, layout_b}, lane);
    WarpMma::FragmentA fragment_a;
    WarpMma::FragmentB fragment_b;
#pragma unroll
    for (int step = 0; step < kBlockK / WarpMma::Policy::MmaShape::kK; ++step) {
      iterator_a.load(fragment_a);
      iterator_b.load(fragment_b);
      ++iterator_a;
      ++iterator_b;
      mma(accumulator, fragment_a, fragment_b, accumulator);
    }
    __syncthreads();  // All warps finish reading before the next tile overwrites it.
  }

  WarpMma::IteratorC iterator_c(
      {shared_c.data() + warp * kWarpN, cutlass::layout::RowMajor(kBlockN)}, lane);
  iterator_c.store(accumulator);
  __syncthreads();
  for (int index = tid; index < kBlockM * kBlockN; index += kThreads) {
    const int row = index / kBlockN;
    const int col = index % kBlockN;
    if (m_base + row < batch && n_base + col < outputs) {
      output[(m_base + row) * outputs + n_base + col] = Element(shared_c.data()[index]);
    }
  }
}

torch::Tensor matmul(const torch::Tensor& x, const torch::Tensor& packed_weight,
                     const torch::Tensor& scales, int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && packed_weight.is_cuda() && scales.is_cuda(),
              "x, packed_weight, and scales must be CUDA tensors");
  TORCH_CHECK(x.device() == packed_weight.device() && x.device() == scales.device(),
              "x, packed_weight, and scales must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && scales.scalar_type() == at::kHalf,
              "x and scales must have float16 dtype");
  TORCH_CHECK(packed_weight.scalar_type() == at::kByte, "packed_weight must have uint8 dtype");
  TORCH_CHECK(x.dim() == 2 && packed_weight.dim() == 2 && scales.dim() == 2,
              "Expected x[B,K], packed_weight[O,K/2], scales[O,groups]");
  TORCH_CHECK(x.is_contiguous() && packed_weight.is_contiguous() && scales.is_contiguous(),
              "All inputs must be contiguous");
  const int64_t batch = x.size(0), inputs = x.size(1), outputs = packed_weight.size(0);
  TORCH_CHECK(batch > 0 && inputs > 0 && outputs > 0, "B, K, and O must be positive");
  TORCH_CHECK(batch <= std::numeric_limits<int>::max() && inputs <= std::numeric_limits<int>::max() &&
              outputs <= std::numeric_limits<int>::max(), "Dimensions must fit int32");
  TORCH_CHECK(inputs % 2 == 0 && packed_weight.size(1) == inputs / 2,
              "K must be even and packed_weight must have shape [O,K/2]");
  TORCH_CHECK(group_size == -1 || group_size == 32 || group_size == 128,
              "group_size must be -1, 32, or 128");
  TORCH_CHECK(group_size == -1 || inputs % group_size == 0, "group_size must divide K");
  const int64_t groups = group_size == -1 ? 1 : inputs / group_size;
  TORCH_CHECK(scales.size(0) == outputs && scales.size(1) == groups,
              "scales must have shape [O,K/group_size], or [O,1] for group_size=-1");

  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getDeviceProperties(x.get_device());
  TORCH_CHECK(properties->major >= 8, "CUTLASS warp HMMA baseline requires compute capability >= 8.0");
  const int64_t tiles_n = (outputs + kBlockN - 1) / kBlockN;
  const int64_t blocks = ((batch + kBlockM - 1) / kBlockM) * tiles_n;
  TORCH_CHECK(blocks <= properties->maxGridSize[0], "Output tile count exceeds the CUDA grid limit");
  auto output = torch::empty({batch, outputs}, x.options());
  const auto* a = reinterpret_cast<const Element*>(x.data_ptr<at::Half>());
  const auto* b = packed_weight.data_ptr<uint8_t>();
  const auto* s = reinterpret_cast<const Element*>(scales.data_ptr<at::Half>());
  auto* c = reinterpret_cast<Element*>(output.data_ptr<at::Half>());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
#define LAUNCH(G) fused_w4a16<G><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>( \
    a, b, s, c, static_cast<int>(batch), static_cast<int>(outputs), static_cast<int>(inputs), static_cast<int>(tiles_n))
  if (group_size == -1) {
    LAUNCH(-1);
  } else if (group_size == 32) {
    LAUNCH(32);
  } else {
    LAUNCH(128);
  }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tile_name", [] { return "tb16x64x32_warp16x16x32_s1_fused_signed_w4a16"; });
  m.def("matmul", &matmul, "Fused signed INT4 decode/scale plus CUTLASS FP16 warp HMMA (FP32 accumulation)",
        pybind11::arg("x"), pybind11::arg("packed_weight"), pybind11::arg("scales"),
        pybind11::arg("group_size") = 128);
}
