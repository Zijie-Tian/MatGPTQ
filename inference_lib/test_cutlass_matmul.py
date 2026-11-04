"""CUTLASS FP16, W4A4, and W4A16 contracts on an explicitly selected SM80 GPU.

Run pytest with --import-mode=importlib. Missing GPU selection skips before any
CUDA query or backend load/build. These tests do not benchmark kernels.
"""

import os
from pathlib import Path
import re
import sys

if Path(sys.prefix).resolve() != Path("/mnt/raid/tzj/anaconda3/envs/matgptq").resolve():
    raise RuntimeError("CUTLASS tests require the existing Conda environment matgptq")

import pytest
import torch

FP16_TILE_IDS = tuple(range(8))
RTOL, ATOL = 1e-3, 2e-4


@pytest.fixture(scope="module")
def selected_device():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", visible):
        pytest.skip("Select one authorized GPU UUID in CUDA_VISIBLE_DEVICES")
    from inference_lib.bench_cutlass_matgptq import make_gpu_guard

    # Strict exclusion is the default; permit idle residents only by explicit opt-in.
    allow_residents = os.environ.get("MATGPTQ_TEST_ALLOW_RESIDENT_PROCESSES") == "1"
    guard = make_gpu_guard(visible, {}, allow_resident_processes=allow_residents)
    guard("before CUDA initialization")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        pytest.skip("Exactly one selected CUDA device must be available")
    if torch.cuda.get_device_capability(0) != (8, 0):
        pytest.skip("The full eight-candidate test matrix targets SM80")
    return torch.device("cuda", 0)


@pytest.fixture(scope="module")
def fp16_backend(selected_device):
    from inference_lib.cutlass_backend import load_cutlass_backend

    extension = load_cutlass_backend()
    names = extension.tile_names()
    assert len(names) == len(FP16_TILE_IDS) == len(set(names))
    return extension


def make_fp16_inputs(batch, out_features, in_features, device):
    generator = torch.Generator(device="cpu").manual_seed(
        1200 + batch + out_features + in_features
    )
    x_cpu = (torch.randn(batch, in_features, generator=generator) * 0.25).half()
    weight_cpu = (torch.randn(out_features, in_features, generator=generator) * 0.25).half()
    return x_cpu, weight_cpu, x_cpu.to(device), weight_cpu.to(device)


def fp16_reference(x_cpu, weight_cpu):
    # Independent CPU float64 accumulation, rounded to the FP16 output format.
    return (x_cpu.double() @ weight_cpu.double().T).half()


def assert_fp16_output(actual, expected, device):
    assert actual.device == device
    assert actual.dtype == torch.float16
    assert actual.is_contiguous()
    assert tuple(actual.shape) == tuple(expected.shape)
    torch.testing.assert_close(actual.cpu(), expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("tile_id", FP16_TILE_IDS)
@pytest.mark.parametrize("batch", [1, 8, 17, 32])
@pytest.mark.parametrize(
    "out_features,in_features", [(24, 16), (136, 72), (264, 264)],
    ids=["small-tail", "tile-tail", "multiple-k-iterations"],
)
def test_fp16_matches_reference(
    fp16_backend, selected_device, tile_id, batch, out_features, in_features
):
    x_cpu, weight_cpu, x, weight = make_fp16_inputs(batch, out_features, in_features, selected_device)
    assert_fp16_output(fp16_backend.matmul(x, weight, tile_id), fp16_reference(x_cpu, weight_cpu), selected_device)


@pytest.mark.parametrize("tile_id", FP16_TILE_IDS)
def test_fp16_uses_current_nondefault_stream(fp16_backend, selected_device, tile_id):
    x_cpu, weight_cpu, x, weight = make_fp16_inputs(17, 136, 264, selected_device)
    current = torch.cuda.current_stream(selected_device)
    stream = torch.cuda.Stream(device=selected_device)
    stream.wait_stream(current)
    changed_x = (x_cpu.float() * -0.5).half()
    with torch.cuda.stream(stream):
        x.copy_(changed_x)
        actual = fp16_backend.matmul(x, weight, tile_id).clone()
    current.wait_stream(stream)
    assert_fp16_output(actual, fp16_reference(changed_x, weight_cpu), selected_device)


@pytest.mark.parametrize("tile_id", FP16_TILE_IDS)
def test_fp16_cuda_graph_replay_reads_updated_input(fp16_backend, selected_device, tile_id):
    x_cpu, weight_cpu, x, weight = make_fp16_inputs(8, 136, 264, selected_device)
    stream = torch.cuda.Stream(device=selected_device)
    stream.wait_stream(torch.cuda.current_stream(selected_device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            fp16_backend.matmul(x, weight, tile_id)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = fp16_backend.matmul(x, weight, tile_id)
    graph.replay()
    first_output = actual.cpu()
    torch.testing.assert_close(first_output, fp16_reference(x_cpu, weight_cpu), rtol=RTOL, atol=ATOL)
    input_address = x.data_ptr()
    changed_x = (x_cpu.float() * -0.5).half()
    x.copy_(changed_x)
    assert x.data_ptr() == input_address
    graph.replay()
    assert_fp16_output(actual, fp16_reference(changed_x, weight_cpu), selected_device)
    assert not torch.equal(actual.cpu(), first_output)


@pytest.mark.parametrize("tile_id", [-1, 8])
def test_fp16_rejects_unknown_tile(fp16_backend, selected_device, tile_id):
    x = torch.zeros((8, 32), dtype=torch.float16, device=selected_device)
    weight = torch.zeros((24, 32), dtype=torch.float16, device=selected_device)
    with pytest.raises(RuntimeError, match="tile_id"):
        fp16_backend.matmul(x, weight, tile_id)


@pytest.mark.parametrize(
    "invalid",
    [
        "activation_dtype", "weight_dtype", "activation_rank", "weight_rank",
        "contracted_dimension", "activation_noncontiguous", "weight_noncontiguous",
        "k_alignment", "o_alignment", "empty_batch", "empty_out", "empty_k",
        "cpu_activation", "cpu_weight", "cpu_both",
        "activation_pointer_alignment", "weight_pointer_alignment",
    ],
)
def test_fp16_rejects_invalid_input(fp16_backend, selected_device, invalid):
    def empty(shape, *, device=selected_device, dtype=torch.float16):
        return torch.empty(shape, device=device, dtype=dtype)

    x, weight = empty((8, 32)), empty((24, 32))
    if invalid == "activation_dtype":
        x = empty((8, 32), dtype=torch.float32)
    elif invalid == "weight_dtype":
        weight = empty((24, 32), dtype=torch.bfloat16)
    elif invalid == "activation_rank":
        x = empty((1, 8, 32))
    elif invalid == "weight_rank":
        weight = empty((1, 24, 32))
    elif invalid == "contracted_dimension":
        weight = empty((24, 40))
    elif invalid == "activation_noncontiguous":
        x = empty((8, 64))[:, ::2]
        assert not x.is_contiguous()
    elif invalid == "weight_noncontiguous":
        weight = empty((24, 64))[:, ::2]
        assert not weight.is_contiguous()
    elif invalid == "k_alignment":
        x, weight = empty((8, 33)), empty((24, 33))
    elif invalid == "o_alignment":
        weight = empty((25, 32))
    elif invalid == "empty_batch":
        x = empty((0, 32))
    elif invalid == "empty_out":
        weight = empty((0, 32))
    elif invalid == "empty_k":
        x, weight = empty((8, 0)), empty((24, 0))
    elif invalid == "cpu_activation":
        x = empty((8, 32), device="cpu")
    elif invalid == "cpu_weight":
        weight = empty((24, 32), device="cpu")
    elif invalid == "cpu_both":
        x, weight = empty((8, 32), device="cpu"), empty((24, 32), device="cpu")
    elif invalid == "activation_pointer_alignment":
        x = empty((8 * 32 + 1,))[1:].view(8, 32)
        assert x.is_contiguous() and x.data_ptr() % 16 != 0
    elif invalid == "weight_pointer_alignment":
        weight = empty((24 * 32 + 1,))[1:].view(24, 32)
        assert weight.is_contiguous() and weight.data_ptr() % 16 != 0
    else:
        raise AssertionError(f"Unhandled invalid-input case: {invalid}")

    with pytest.raises(RuntimeError):
        fp16_backend.matmul(x, weight, 0)


# W4A4: exact INT32 accumulation from production-packed signed nibbles.
@pytest.fixture(scope="module")
def w4a4_pack(selected_device):
    from inference_lib.cutlass_backend import pack_int4

    return pack_int4


@pytest.fixture(scope="module")
def w4a4_backend(selected_device):
    from inference_lib.cutlass_backend import load_cutlass_backend

    return load_cutlass_backend(precision="w4a4")


def make_w4a4_inputs(batch, out_features, in_features):
    generator = torch.Generator(device="cpu").manual_seed(6400 + batch + out_features + in_features)
    x = torch.randint(-8, 8, (batch, in_features), dtype=torch.int8, generator=generator)
    weight = torch.randint(-8, 8, (out_features, in_features), dtype=torch.int8, generator=generator)
    x[0, :2] = torch.tensor([-8, 7], dtype=torch.int8)
    weight[0, :2] = torch.tensor([7, -8], dtype=torch.int8)
    if batch > 1:
        assert not torch.equal(x[0], x[1])
    assert not torch.equal(weight[0], weight[1])
    return x, weight


def w4a4_reference(x, weight):
    return x.to(torch.int64) @ weight.to(torch.int64).T


def assert_w4a4_output(actual, expected, device):
    assert actual.device == device
    assert actual.dtype == torch.int32
    assert actual.is_contiguous()
    assert tuple(actual.shape) == tuple(expected.shape)
    assert torch.equal(actual.cpu().to(torch.int64), expected)


@pytest.mark.parametrize("batch", [1, 8, 17, 32])
@pytest.mark.parametrize("out_features", [16, 132])
@pytest.mark.parametrize("in_features", [32, 96, 288, 1408])
def test_w4a4_exact_integer_reference(w4a4_backend, selected_device, w4a4_pack, batch, out_features, in_features):
    pack = w4a4_pack
    x, weight = make_w4a4_inputs(batch, out_features, in_features)
    actual = w4a4_backend.matmul(pack(x).to(selected_device), pack(weight).to(selected_device))
    assert_w4a4_output(actual, w4a4_reference(x, weight), selected_device)


@pytest.mark.parametrize("in_features,perturb_first", [(1408, False), (262176, True)])
def test_w4a4_preserves_large_integer_accumulators(w4a4_backend, selected_device, w4a4_pack, in_features, perturb_first):
    pack = w4a4_pack
    x = torch.full((1, in_features), -8, dtype=torch.int8)
    weight = torch.full((4, in_features), -8, dtype=torch.int8)
    if perturb_first:
        x[:, 0] = -7
        weight[:, 0] = -7
    expected_value = 64 * in_features - (15 if perturb_first else 0)
    assert expected_value == (16779249 if perturb_first else 90112)
    expected = torch.full((1, 4), expected_value, dtype=torch.int64)
    assert torch.equal(w4a4_reference(x, weight), expected)
    actual = w4a4_backend.matmul(pack(x).to(selected_device), pack(weight).to(selected_device))
    assert_w4a4_output(actual, expected, selected_device)


def test_w4a4_uses_current_nondefault_stream(w4a4_backend, selected_device, w4a4_pack):
    pack = w4a4_pack
    x, weight = make_w4a4_inputs(17, 132, 288)
    packed_x, packed_weight = pack(x).to(selected_device), pack(weight).to(selected_device)
    changed_x = torch.flip(x, dims=[1]).contiguous()
    current = torch.cuda.current_stream(selected_device)
    stream = torch.cuda.Stream(device=selected_device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        packed_x.copy_(pack(changed_x))
        actual = w4a4_backend.matmul(packed_x, packed_weight).clone()
    current.wait_stream(stream)
    assert_w4a4_output(actual, w4a4_reference(changed_x, weight), selected_device)


def test_w4a4_cuda_graph_replay_reads_updated_packed_input(w4a4_backend, selected_device, w4a4_pack):
    pack = w4a4_pack
    x, weight = make_w4a4_inputs(8, 132, 288)
    packed_x, packed_weight = pack(x).to(selected_device), pack(weight).to(selected_device)
    stream = torch.cuda.Stream(device=selected_device)
    stream.wait_stream(torch.cuda.current_stream(selected_device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            w4a4_backend.matmul(packed_x, packed_weight)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = w4a4_backend.matmul(packed_x, packed_weight)
    graph.replay()
    assert_w4a4_output(actual, w4a4_reference(x, weight), selected_device)
    first = actual.cpu()
    address = packed_x.data_ptr()
    changed_x = torch.flip(x, dims=[1]).contiguous()
    packed_x.copy_(pack(changed_x))
    assert packed_x.data_ptr() == address
    graph.replay()
    assert_w4a4_output(actual, w4a4_reference(changed_x, weight), selected_device)
    assert not torch.equal(first, actual.cpu())


@pytest.mark.parametrize("x_value,weight_value", [(-8, 7), (7, 7)])
def test_w4a4_signed_boundary_products(w4a4_backend, selected_device, w4a4_pack, x_value, weight_value):
    pack = w4a4_pack
    x = torch.full((1, 1408), x_value, dtype=torch.int8)
    weight = torch.full((4, 1408), weight_value, dtype=torch.int8)
    expected = torch.full((1, 4), x_value * weight_value * 1408, dtype=torch.int64)
    actual = w4a4_backend.matmul(pack(x).to(selected_device), pack(weight).to(selected_device))
    assert_w4a4_output(actual, expected, selected_device)


@pytest.mark.parametrize(
    "invalid",
    [
        "activation_dtype", "weight_dtype", "activation_rank", "weight_rank",
        "contracted_dimension", "activation_noncontiguous", "weight_noncontiguous",
        "k_alignment", "o_alignment", "empty_batch", "empty_out", "empty_k",
        "cpu_activation", "cpu_weight", "cpu_both",
        "activation_pointer_alignment", "weight_pointer_alignment",
    ],
)
def test_w4a4_rejects_invalid_packed_input(w4a4_backend, selected_device, invalid):
    def empty(shape, *, device=selected_device, dtype=torch.uint8):
        return torch.empty(shape, device=device, dtype=dtype)

    packed_x, packed_weight = empty((8, 16)), empty((16, 16))
    if invalid == "activation_dtype":
        packed_x = empty((8, 16), dtype=torch.int8)
    elif invalid == "weight_dtype":
        packed_weight = empty((16, 16), dtype=torch.float16)
    elif invalid == "activation_rank":
        packed_x = empty((1, 8, 16))
    elif invalid == "weight_rank":
        packed_weight = empty((1, 16, 16))
    elif invalid == "contracted_dimension":
        packed_weight = empty((16, 32))
    elif invalid == "activation_noncontiguous":
        packed_x = empty((8, 32))[:, ::2]
        assert not packed_x.is_contiguous()
    elif invalid == "weight_noncontiguous":
        packed_weight = empty((16, 32))[:, ::2]
        assert not packed_weight.is_contiguous()
    elif invalid == "k_alignment":
        packed_x, packed_weight = empty((8, 17)), empty((16, 17))
    elif invalid == "o_alignment":
        packed_weight = empty((18, 16))
    elif invalid == "empty_batch":
        packed_x = empty((0, 16))
    elif invalid == "empty_out":
        packed_weight = empty((0, 16))
    elif invalid == "empty_k":
        packed_x, packed_weight = empty((8, 0)), empty((16, 0))
    elif invalid == "cpu_activation":
        packed_x = empty((8, 16), device="cpu")
    elif invalid == "cpu_weight":
        packed_weight = empty((16, 16), device="cpu")
    elif invalid == "cpu_both":
        packed_x, packed_weight = empty((8, 16), device="cpu"), empty((16, 16), device="cpu")
    elif invalid == "activation_pointer_alignment":
        packed_x = empty((8 * 16 + 1,))[1:].view(8, 16)
        assert packed_x.is_contiguous() and packed_x.data_ptr() % 16 != 0
    elif invalid == "weight_pointer_alignment":
        packed_weight = empty((16 * 16 + 1,))[1:].view(16, 16)
        assert packed_weight.is_contiguous() and packed_weight.data_ptr() % 16 != 0
    else:
        raise AssertionError(f"Unhandled invalid-input case: {invalid}")
    with pytest.raises(RuntimeError):
        w4a4_backend.matmul(packed_x, packed_weight)


# W4A16: independently packed weights and rounded-dequantization references.
W4A16_GROUP_SIZE = 128


def w4a16_cpu_reference(x, logical_weight, scales, group_size=W4A16_GROUP_SIZE):
    """Round each dequantized weight to FP16 before FP64 reference accumulation.

    The kernel accumulates in FP32; the high-precision CPU sum is a reference,
    not a claim of bit-identical FP32 summation order.
    """
    assert x.device.type == logical_weight.device.type == scales.device.type == "cpu"
    group = logical_weight.shape[1] if group_size == -1 else group_size
    expanded = scales.double().repeat_interleave(group, dim=1)
    dequantized = (logical_weight.double() * expanded).half()
    return (x.double() @ dequantized.double().T).half()


def w4a16_cpu_pack(logical_weight):
    """Independent CPU arithmetic packing; does not call the benchmark helper."""
    assert logical_weight.device.type == "cpu" and logical_weight.dtype == torch.int8
    values = logical_weight.to(torch.int16).remainder(16)
    return (values[:, ::2] + 16 * values[:, 1::2]).to(torch.uint8).contiguous()


@pytest.fixture(scope="module")
def w4a16_backend(selected_device):
    from inference_lib.cutlass_backend import load_cutlass_backend
    return load_cutlass_backend(precision="w4a16")


def make_w4a16_inputs(batch, k, out_features=128, group_size=W4A16_GROUP_SIZE):
    generator = torch.Generator(device="cpu").manual_seed(4160 + batch + k)
    x = (torch.randn(batch, k, generator=generator) * 0.25).half()
    weight = torch.randint(-8, 8, (out_features, k), dtype=torch.int8, generator=generator)
    groups = 1 if group_size == -1 else k // group_size
    scales = (0.01 + torch.rand(out_features, groups, generator=generator) * 0.09).half()
    weight[0, :2] = torch.tensor([-8, 7], dtype=torch.int8)
    assert bool((x != x.round()).any())
    assert scales.unique().numel() > 1
    return x, weight, scales


def assert_w4a16_output(actual, expected, device):
    assert actual.device == device and actual.dtype == torch.float16
    assert actual.is_contiguous() and tuple(actual.shape) == tuple(expected.shape)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("batch", [1, 8, 17, 32])
@pytest.mark.parametrize("k", [128, 256, 1024])
def test_w4a16_fractional_inputs_nonuniform_scales(w4a16_backend, selected_device, batch, k):
    x, weight, scales = make_w4a16_inputs(batch, k)
    actual = w4a16_backend.matmul(x.to(selected_device), w4a16_cpu_pack(weight).to(selected_device), scales.to(selected_device), W4A16_GROUP_SIZE)
    assert_w4a16_output(actual, w4a16_cpu_reference(x, weight, scales), selected_device)


@pytest.mark.parametrize("batch,out_features,k,group", [(17, 19, 34, -1), (8, 20, 96, 32)])
def test_w4a16_group_choices_and_predicated_tails(w4a16_backend, selected_device, batch, out_features, k, group):
    x, weight, scales = make_w4a16_inputs(batch, k, out_features, group)
    actual = w4a16_backend.matmul(x.to(selected_device), w4a16_cpu_pack(weight).to(selected_device), scales.to(selected_device), group)
    assert_w4a16_output(actual, w4a16_cpu_reference(x, weight, scales, group), selected_device)


def test_w4a16_scalar_global_loads_accept_unaligned_base_pointers(w4a16_backend, selected_device):
    x_cpu, weight, scales_cpu = make_w4a16_inputs(1, 34, 19, -1)
    x = torch.empty(x_cpu.numel() + 1, dtype=torch.float16, device=selected_device)[1:].view_as(x_cpu)
    packed_cpu = w4a16_cpu_pack(weight)
    packed = torch.empty(packed_cpu.numel() + 1, dtype=torch.uint8, device=selected_device)[1:].view_as(packed_cpu)
    scales = torch.empty(scales_cpu.numel() + 1, dtype=torch.float16, device=selected_device)[1:].view_as(scales_cpu)
    for destination, source in ((x, x_cpu), (packed, packed_cpu), (scales, scales_cpu)):
        destination.copy_(source)
        assert destination.is_contiguous() and destination.data_ptr() % 16 != 0
    assert_w4a16_output(w4a16_backend.matmul(x, packed, scales, -1), w4a16_cpu_reference(x_cpu, weight, scales_cpu, -1), selected_device)


def test_w4a16_signed_boundary_bytes_and_fractional_scales(w4a16_backend, selected_device):
    x = torch.linspace(-0.25, 0.5, 128).half().reshape(1, 128)
    logical = torch.tensor([-8, 7], dtype=torch.int8).repeat(128, 64)
    packed = torch.full((128, 64), 0x78, dtype=torch.uint8, device=selected_device)
    scales = torch.linspace(0.01, 0.1, 128).half().reshape(128, 1)
    actual = w4a16_backend.matmul(x.to(selected_device), packed, scales.to(selected_device), W4A16_GROUP_SIZE)
    assert_w4a16_output(actual, w4a16_cpu_reference(x, logical, scales), selected_device)


def test_w4a16_current_nondefault_stream(w4a16_backend, selected_device):
    x_cpu, weight_cpu, scales_cpu = make_w4a16_inputs(17, 256)
    x, packed, scales = x_cpu.to(selected_device), w4a16_cpu_pack(weight_cpu).to(selected_device), scales_cpu.to(selected_device)
    changed_x = (x_cpu.float() * -0.5).half()
    changed_scales = (scales_cpu.float() * 1.5).half()
    new_x, new_scales = changed_x.to(selected_device), changed_scales.to(selected_device)
    current = torch.cuda.current_stream(selected_device)
    stream = torch.cuda.Stream(device=selected_device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        x.copy_(new_x)
        scales.copy_(new_scales)
        actual = w4a16_backend.matmul(x, packed, scales, W4A16_GROUP_SIZE).clone()
    current.wait_stream(stream)
    assert_w4a16_output(actual, w4a16_cpu_reference(changed_x, weight_cpu, changed_scales), selected_device)


def test_w4a16_cuda_graph_reads_updated_activation_weight_and_scales(w4a16_backend, selected_device):
    x_cpu, weight_cpu, scales_cpu = make_w4a16_inputs(8, 256)
    x, packed, scales = x_cpu.to(selected_device), w4a16_cpu_pack(weight_cpu).to(selected_device), scales_cpu.to(selected_device)
    stream = torch.cuda.Stream(device=selected_device)
    stream.wait_stream(torch.cuda.current_stream(selected_device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            w4a16_backend.matmul(x, packed, scales, W4A16_GROUP_SIZE)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = w4a16_backend.matmul(x, packed, scales, W4A16_GROUP_SIZE)
    graph.replay()
    assert_w4a16_output(actual, w4a16_cpu_reference(x_cpu, weight_cpu, scales_cpu), selected_device)
    first = actual.cpu()
    pointers = [tensor.data_ptr() for tensor in (x, packed, scales)]
    changed_x = (x_cpu.float() * -0.5).half()
    changed_weight = weight_cpu.flip(1).contiguous()
    changed_scales = (scales_cpu.float() * 1.5).half()
    x.copy_(changed_x)
    packed.copy_(w4a16_cpu_pack(changed_weight))
    scales.copy_(changed_scales)
    assert pointers == [tensor.data_ptr() for tensor in (x, packed, scales)]
    graph.replay()
    assert_w4a16_output(actual, w4a16_cpu_reference(changed_x, changed_weight, changed_scales), selected_device)
    assert not torch.equal(actual.cpu(), first)


@pytest.mark.parametrize("invalid", [
    "activation_dtype", "weight_dtype", "scale_dtype", "activation_rank", "weight_rank", "scale_rank",
    "contracted_dimension", "scale_rows", "scale_groups", "activation_noncontiguous", "weight_noncontiguous",
    "scale_noncontiguous", "empty_batch", "empty_out", "empty_k", "cpu_activation", "cpu_weight", "cpu_scales",
])
def test_w4a16_rejects_invalid_inputs(w4a16_backend, selected_device, invalid):
    x = torch.zeros((8, 256), dtype=torch.float16, device=selected_device)
    packed = torch.zeros((128, 128), dtype=torch.uint8, device=selected_device)
    scales = torch.ones((128, 2), dtype=torch.float16, device=selected_device)
    group = W4A16_GROUP_SIZE
    if invalid == "activation_dtype":
        x = x.float()
    elif invalid == "weight_dtype":
        packed = packed.to(torch.int8)
    elif invalid == "scale_dtype":
        scales = scales.float()
    elif invalid == "activation_rank":
        x = x.unsqueeze(0)
    elif invalid == "weight_rank":
        packed = packed.unsqueeze(0)
    elif invalid == "scale_rank":
        scales = scales.flatten()
    elif invalid == "contracted_dimension":
        packed = packed[:, :64].contiguous()
    elif invalid == "scale_rows":
        scales = scales[:127].contiguous()
    elif invalid == "scale_groups":
        scales = scales[:, :1].contiguous()
    elif invalid == "activation_noncontiguous":
        x = torch.zeros((8, 512), dtype=torch.float16, device=selected_device)[:, ::2]
    elif invalid == "weight_noncontiguous":
        packed = torch.zeros((128, 256), dtype=torch.uint8, device=selected_device)[:, ::2]
    elif invalid == "scale_noncontiguous":
        scales = torch.ones((128, 4), dtype=torch.float16, device=selected_device)[:, ::2]
    elif invalid == "empty_batch":
        x = x[:0]
    elif invalid == "empty_out":
        packed, scales = packed[:0], scales[:0]
    elif invalid == "empty_k":
        x, packed, scales = x[:, :0], packed[:, :0], scales[:, :0]
    elif invalid == "cpu_activation":
        x = x.cpu()
    elif invalid == "cpu_weight":
        packed = packed.cpu()
    elif invalid == "cpu_scales":
        scales = scales.cpu()
    else:
        raise AssertionError(invalid)
    with pytest.raises(RuntimeError):
        w4a16_backend.matmul(x, packed, scales, group)


@pytest.mark.parametrize("group", [-2, 0, 16, 64])
def test_w4a16_rejects_unsupported_group_choices(w4a16_backend, selected_device, group):
    x = torch.zeros((1, 256), dtype=torch.float16, device=selected_device)
    packed = torch.zeros((19, 128), dtype=torch.uint8, device=selected_device)
    groups = 256 // group if group > 0 else 1
    scales = torch.ones((19, groups), dtype=torch.float16, device=selected_device)
    with pytest.raises(RuntimeError):
        w4a16_backend.matmul(x, packed, scales, group)


@pytest.mark.parametrize("group,k", [(128, 192), (32, 34)])
def test_w4a16_rejects_nondividing_groups(w4a16_backend, selected_device, group, k):
    x = torch.zeros((1, k), dtype=torch.float16, device=selected_device)
    packed = torch.zeros((19, k // 2), dtype=torch.uint8, device=selected_device)
    scales = torch.ones((19, k // group), dtype=torch.float16, device=selected_device)
    with pytest.raises(RuntimeError):
        w4a16_backend.matmul(x, packed, scales, group)
