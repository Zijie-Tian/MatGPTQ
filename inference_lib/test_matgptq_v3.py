"""Operator-only regression coverage for the V3 asynchronous pipeline.

Run against the intended isolated extension build with one physical GPU UUID in
CUDA_VISIBLE_DEVICES. These numerical checks do not prove which CUDA symbol was
dispatched: verify gptq_matryoshkaV3 separately with the profiling harness.
"""

import os

import pytest
import torch
import torch.nn.functional as F

from matgptq_cuda.matgptq_linear import MatGPTQLinear


V2_FLAG = 1 << 2
V3_FLAG = 1 << 3
DTYPES = [torch.float16, torch.bfloat16]
BITWIDTHS = [2, 3, 4, 6, 8]
GROUP_SIZES = [-1, 32, 128]
# Cover a partial first stage, exact stages, odd/even stage counts, partial
# final stages, and multiple original 1024-channel pages.
REDUCTION_SIZES = [256, 512, 768, 1024, 1280, 1536, 2048, 4096]
TOLERANCES = {
    torch.float16: (2e-3, 5e-3, 1e-3),
    torch.bfloat16: (2e-2, 5e-2, 1e-2),
}


@pytest.fixture(scope="module", autouse=True)
def _selected_gpu():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert visible.startswith("GPU-") and "," not in visible, (
        "Select one physical GPU by UUID through CUDA_VISIBLE_DEVICES"
    )
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable on the selected GPU")
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
    assert actual_uuid.lower().removeprefix("gpu-") == visible.lower().removeprefix("gpu-")


def _case(batch_size, n_in_features, bitwidth, group_size, dtype):
    n_out_features = 128
    generator = torch.Generator(device="cpu").manual_seed(
        20261104 + bitwidth * 10000 + batch_size * 128 + n_in_features + group_size
    )
    qweights = torch.randint(
        0, 1 << bitwidth, (n_out_features, n_in_features),
        dtype=torch.uint8, generator=generator,
    )
    gs = n_in_features if group_size == -1 else group_size
    scales = (
        torch.rand((n_out_features, n_in_features // gs), generator=generator) * 0.01 + 0.001
    ).to(dtype)
    x = (torch.randn((batch_size, n_in_features), generator=generator) * 0.25).to(dtype).cuda()
    module = MatGPTQLinear(qweights, scales, bitwidth, group_size).cuda().eval()
    return x, qweights, scales, module


def _reference(x, qweights, scales, bitwidth, group_size):
    """Use independent dequantization and FP64 accumulation, not V2 outputs."""
    centered = (qweights.to(device=x.device, dtype=torch.int32) - (1 << (bitwidth - 1))).to(x.dtype)
    scales = scales.to(device=x.device)
    if group_size == -1:
        weight = centered
    else:
        # Group scaling rounds to the operand dtype before the kernel's MMA.
        weight = (
            centered.reshape(centered.shape[0], -1, group_size) * scales.unsqueeze(-1)
        ).reshape_as(centered)
    result = F.linear(x.double(), weight.double())
    if group_size == -1:
        # Per-channel scaling is deferred until after the sliced-K reduction.
        result = result * scales.reshape(1, -1).double()
    return (result * (1 << (8 - bitwidth))).to(x.dtype)


def _run(module, x, selector):
    module.flag = (int(module.flag) & ~(V2_FLAG | V3_FLAG)) | selector
    return module(x)


def _assert_reference(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all().item()
    assert torch.isfinite(expected).all().item()
    rtol, atol, relative_l2_limit = TOLERANCES[actual.dtype]
    a, b = actual.double(), expected.double()
    delta = a - b
    relative_l2 = (
        torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(b).clamp_min(1e-12)
    ).item()
    max_abs = delta.abs().max().item()
    assert torch.allclose(a, b, rtol=rtol, atol=atol), (
        f"max_abs={max_abs}, relative_l2={relative_l2}, rtol={rtol}, atol={atol}"
    )
    assert relative_l2 <= relative_l2_limit, relative_l2


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("bitwidth", BITWIDTHS)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("batch_size", [8, 16])
@pytest.mark.parametrize("n_in_features", REDUCTION_SIZES)
@torch.inference_mode()
def test_v3_pipeline_matches_v2_and_reference(
    batch_size, n_in_features, bitwidth, group_size, dtype,
):
    x, qweights, scales, module = _case(batch_size, n_in_features, bitwidth, group_size, dtype)
    expected = _reference(x, qweights, scales, bitwidth, group_size)
    v2 = _run(module, x, V2_FLAG)
    v3 = _run(module, x, V3_FLAG)
    torch.cuda.synchronize()
    _assert_reference(v2, expected)
    _assert_reference(v3, expected)
    # Pipeline-only changes preserve each warp's arithmetic/reduction order.
    assert torch.equal(v3, v2), "V3 changed numerical results relative to V2"


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("batch_size", [8, 16])
@torch.inference_mode()
def test_v3_combined_selector_preserves_output(batch_size, group_size, dtype):
    x, qweights, scales, module = _case(batch_size, 1536, 4, group_size, dtype)
    expected = _reference(x, qweights, scales, 4, group_size)
    v3 = _run(module, x, V3_FLAG)
    combined = _run(module, x, V2_FLAG | V3_FLAG)
    torch.cuda.synchronize()
    _assert_reference(combined, expected)
    assert torch.equal(combined, v3)


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("bitwidth", BITWIDTHS)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("batch_size", [1, 2, 4])
@torch.inference_mode()
def test_v3_flag_preserves_small_batch_simt(batch_size, bitwidth, group_size, dtype):
    x, qweights, scales, module = _case(batch_size, 1024, bitwidth, group_size, dtype)
    expected = _reference(x, qweights, scales, bitwidth, group_size)
    original = _run(module, x, 0)
    flagged = _run(module, x, V3_FLAG)
    combined = _run(module, x, V2_FLAG | V3_FLAG)
    torch.cuda.synchronize()
    _assert_reference(original, expected)
    _assert_reference(flagged, expected)
    _assert_reference(combined, expected)
    assert torch.equal(flagged, original)
    assert torch.equal(combined, original)
