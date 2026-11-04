#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/integer_subbyte.h>
#include <cstdint>
#include <limits>

namespace {

// One dense integer GEMM, not weight-only inference: both operands are signed
// INT4 and the output is INT32, with no scales, zero points, or dequantization.
// Bytes hold the even element in the low nibble and the odd element in the high
// nibble, using two's-complement codes in [-8, 7]. CUTLASS strides count logical
// INT4 elements, not packed bytes. The fixed tile matches MxMoE's W4A4 reference.
using Gemm = cutlass::gemm::device::Gemm<
    cutlass::int4b_t, cutlass::layout::RowMajor,
    cutlass::int4b_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::RowMajor,
    int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>,
    cutlass::gemm::GemmShape<16, 8, 64>,
    cutlass::epilogue::thread::LinearCombination<int32_t, 4, int32_t, int32_t>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3, 32, 32, false, cutlass::arch::OpMultiplyAddSaturate>;

void check_status(cutlass::Status status, const char* operation) {
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS W4A4 ", operation, " failed: ", cutlass::cutlassGetStatusString(status));
}

torch::Tensor matmul(const torch::Tensor& packed_x, const torch::Tensor& packed_weight) {
  TORCH_CHECK(packed_x.is_cuda() && packed_weight.is_cuda(), "packed_x and packed_weight must be CUDA tensors");
  TORCH_CHECK(packed_x.device() == packed_weight.device(), "packed operands must be on the same CUDA device");
  TORCH_CHECK(packed_x.scalar_type() == at::kByte && packed_weight.scalar_type() == at::kByte,
              "W4A4 packed operands must have uint8 dtype");
  TORCH_CHECK(packed_x.dim() == 2 && packed_weight.dim() == 2,
              "Expected packed_x[B,K/2] and packed_weight[O,K/2]");
  TORCH_CHECK(packed_x.is_contiguous() && packed_weight.is_contiguous(), "packed operands must be contiguous");
  TORCH_CHECK(packed_x.size(1) == packed_weight.size(1), "packed operands must have matching K/2");
  TORCH_CHECK(packed_x.size(0) > 0 && packed_x.size(1) > 0 && packed_weight.size(0) > 0,
              "B, K, and O must be positive");
  TORCH_CHECK(packed_x.size(0) <= std::numeric_limits<int>::max() &&
              packed_x.size(1) <= std::numeric_limits<int>::max() / 2 &&
              packed_weight.size(0) <= std::numeric_limits<int>::max(),
              "B, logical K, and O must fit CUTLASS int32 dimensions");
  const int m = static_cast<int>(packed_x.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(2 * packed_x.size(1));
  TORCH_CHECK(k % 32 == 0 && n % 4 == 0,
              "Logical K must be a multiple of 32 and O a multiple of 4");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(packed_x.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(packed_weight.data_ptr()) % 16 == 0,
              "packed operand pointers must be 16-byte aligned");

  const c10::cuda::CUDAGuard guard(packed_x.device());
  const auto* properties = at::cuda::getDeviceProperties(packed_x.get_device());
  TORCH_CHECK(properties->major >= 8, "CUTLASS Sm80 TensorOp baseline requires compute capability >= 8.0");
  constexpr size_t shared_bytes = sizeof(Gemm::GemmKernel::SharedStorage);
  TORCH_CHECK(shared_bytes <= properties->sharedMemPerBlockOptin,
              "W4A4 tile needs ", shared_bytes, " shared-memory bytes, device permits ",
              properties->sharedMemPerBlockOptin);
  auto output = torch::empty({m, n}, packed_x.options().dtype(at::kInt));
  auto* a = reinterpret_cast<const cutlass::int4b_t*>(packed_x.data_ptr<uint8_t>());
  auto* b = reinterpret_cast<const cutlass::int4b_t*>(packed_weight.data_ptr<uint8_t>());
  auto* d = output.data_ptr<int32_t>();
  Gemm::Arguments args({m, n, k}, {a, k}, {b, k}, {d, n}, {d, n}, {int32_t(1), int32_t(0)}, 1);
  check_status(Gemm::can_implement(args), "can_implement");
  TORCH_CHECK(Gemm::get_workspace_size(args) == 0, "Unexpected CUTLASS workspace requirement");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(packed_x.get_device());
  Gemm gemm;
  check_status(gemm.initialize(args, nullptr, stream), "initialize");
  check_status(gemm.run(stream), "run");
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tile_name", [] { return "tb64x128x256_warp32x64x256_s3"; });
  m.def("matmul", &matmul,
        "Packed signed W4A4 GEMM: INT32 accumulation/output, saturating MMA, no dequantization",
        pybind11::arg("packed_x"), pybind11::arg("packed_weight"));
}
