#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

// MxMoE SM80 FP16 candidates, but single GEMM: no expert/grouped metadata.
// X(id, block_m, block_n, block_k, warp_m, warp_n, stages)
#define FP16_TILES(X) \
  X(0, 128, 256, 32, 64, 64, 3) \
  X(1, 128, 256, 64, 64, 64, 3) \
  X(2, 128, 128, 64, 64, 64, 4) \
  X(3, 128, 128, 64, 64, 64, 3) \
  X(4, 128, 128, 32, 64, 64, 3) \
  X(5, 64, 128, 64, 32, 64, 4) \
  X(6, 64, 128, 64, 32, 64, 3) \
  X(7, 64, 128, 32, 32, 64, 3)

std::vector<std::string> tile_names() {
#define TILE_NAME(ID, BM, BN, BK, WM, WN, ST) \
  "tb" #BM "x" #BN "x" #BK "_warp" #WM "x" #WN "x" #BK "_s" #ST,
  return {FP16_TILES(TILE_NAME)};
#undef TILE_NAME
}

void check_status(cutlass::Status status, const char* operation) {
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS ", operation, " failed: ", cutlass::cutlassGetStatusString(status));
}

template <int BM, int BN, int BK, int WM, int WN, int Stages>
void launch(const torch::Tensor& x, const torch::Tensor& weight,
            torch::Tensor& output, cudaStream_t stream) {
  using Element = cutlass::half_t;
  using Gemm = cutlass::gemm::device::Gemm<
      Element, cutlass::layout::RowMajor,
      Element, cutlass::layout::ColumnMajor,
      Element, cutlass::layout::RowMajor,
      float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<BM, BN, BK>,
      cutlass::gemm::GemmShape<WM, WN, BK>,
      cutlass::gemm::GemmShape<16, 8, 16>,
      cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, 8, 8, false>;

  const int m = static_cast<int>(x.size(0));
  const int n = static_cast<int>(weight.size(0));
  const int k = static_cast<int>(x.size(1));
  auto* a = reinterpret_cast<const Element*>(x.data_ptr<at::Half>());
  auto* b = reinterpret_cast<const Element*>(weight.data_ptr<at::Half>());
  auto* d = reinterpret_cast<Element*>(output.data_ptr<at::Half>());
  typename Gemm::Arguments args(
      {m, n, k}, {a, k}, {b, k}, {d, n}, {d, n}, {1.0f, 0.0f}, 1);
  check_status(Gemm::can_implement(args), "can_implement");

  const auto* properties = at::cuda::getDeviceProperties(x.get_device());
  constexpr size_t shared_bytes = sizeof(typename Gemm::GemmKernel::SharedStorage);
  TORCH_CHECK(shared_bytes <= properties->sharedMemPerBlockOptin,
              "Selected tile needs ", shared_bytes, " shared-memory bytes, device permits ",
              properties->sharedMemPerBlockOptin, "; choose another tile");
  // Split-K disabled: no cudaMalloc/cudaMemset/workspace or host synchronization.
  TORCH_CHECK(Gemm::get_workspace_size(args) == 0, "Unexpected CUTLASS workspace requirement");
  Gemm gemm;
  check_status(gemm.initialize(args, nullptr, stream), "initialize");
  check_status(gemm.run(stream), "run");
}

torch::Tensor matmul(const torch::Tensor& x, const torch::Tensor& weight, int64_t tile_id) {
  TORCH_CHECK(tile_id >= 0 && tile_id < 8, "tile_id must be in [0, 7]");
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
  TORCH_CHECK(x.device() == weight.device(), "x and weight must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf,
              "CUTLASS dense baseline supports float16 only");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "Expected x[B,K] and weight[O,K]");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "x and weight must be contiguous");
  TORCH_CHECK(x.size(1) == weight.size(1), "x and weight must have matching K");
  TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0 && weight.size(0) > 0,
              "B, K, and O must be positive");
  TORCH_CHECK(x.size(0) <= std::numeric_limits<int>::max() &&
              x.size(1) <= std::numeric_limits<int>::max() &&
              weight.size(0) <= std::numeric_limits<int>::max(),
              "B, K, and O must fit CUTLASS int32 dimensions");
  TORCH_CHECK(x.size(1) % 8 == 0 && weight.size(0) % 8 == 0,
              "K and O must be multiples of 8 for 128-bit vector accesses");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
              "x and weight pointers must be 16-byte aligned");

  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(at::cuda::getDeviceProperties(x.get_device())->major >= 8,
              "CUTLASS Sm80 TensorOp baseline requires compute capability >= 8.0");
  auto output = torch::empty({x.size(0), weight.size(0)}, x.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  switch (tile_id) {
#define DISPATCH(ID, BM, BN, BK, WM, WN, ST) \
    case ID: launch<BM, BN, BK, WM, WN, ST>(x, weight, output, stream); break;
    FP16_TILES(DISPATCH)
#undef DISPATCH
  }
  return output;
}

#undef FP16_TILES
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tile_names", &tile_names, "Stable CUTLASS FP16 tile names in tile_id order");
  m.def("matmul", &matmul, "Dense FP16 x[B,K] @ weight[O,K].T (FP32 accumulation)",
        pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("tile_id"));
}
