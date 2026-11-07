"""Operator-only regression coverage for the canonical V4 (C02) schedule.

Run from the repository root against a rebuilt extension with one GPU UUID in
CUDA_VISIBLE_DEVICES. Numerical equality alone cannot prove V4 dispatch;
verify the gptq_matryoshkaV4 symbol separately with the profiling harness.
"""

import pytest
import torch

from matgptq_cuda.matgptq_linear import MatGPTQLinear
from inference_lib.test_matgptq_v3 import (
    BITWIDTHS,
    DTYPES,
    GROUP_SIZES,
    V2_FLAG,
    V3_FLAG,
    _assert_reference,
    _case,
    _reference,
    _selected_gpu,  # Reuse the UUID-checking fixture; do not mutate V3 globals.
)


V4_FLAG = 1 << 4
SELECTOR_MASK = V2_FLAG | V3_FLAG | V4_FLAG
REDUCTION_SIZES = [256, 512, 768, 1024, 1280, 1536, 2048, 2304, 2560, 4096]
pytestmark = pytest.mark.usefixtures("_selected_gpu")


def _run(module, x, selector):
    module.flag = (int(module.flag) & ~SELECTOR_MASK) | selector
    return module(x)


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("bitwidth", BITWIDTHS)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("batch_size", [8, 16])
@pytest.mark.parametrize("n_in_features", REDUCTION_SIZES)
@torch.inference_mode()
def test_v4_matches_v3_and_reference(
    batch_size, n_in_features, bitwidth, group_size, dtype,
):
    x, qweights, scales, module = _case(batch_size, n_in_features, bitwidth, group_size, dtype)
    expected = _reference(x, qweights, scales, bitwidth, group_size)
    v3 = _run(module, x, V3_FLAG)
    v4 = _run(module, x, V4_FLAG)
    torch.cuda.synchronize()
    _assert_reference(v3, expected)
    _assert_reference(v4, expected)
    assert torch.equal(v4, v3), "V4 changed numerical results relative to V3"


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("batch_size", [8, 16])
@torch.inference_mode()
def test_v4_combined_selector_preserves_output(batch_size, group_size, dtype):
    x, qweights, scales, module = _case(batch_size, 1536, 4, group_size, dtype)
    expected = _reference(x, qweights, scales, 4, group_size)
    v4 = _run(module, x, V4_FLAG)
    combined = _run(module, x, SELECTOR_MASK)
    torch.cuda.synchronize()
    _assert_reference(combined, expected)
    assert torch.equal(combined, v4)


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("bitwidth", BITWIDTHS)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("batch_size", [1, 2, 4])
@torch.inference_mode()
def test_v4_flag_preserves_small_batch_simt(batch_size, bitwidth, group_size, dtype):
    x, qweights, scales, module = _case(batch_size, 1024, bitwidth, group_size, dtype)
    expected = _reference(x, qweights, scales, bitwidth, group_size)
    original = _run(module, x, 0)
    flagged = _run(module, x, V4_FLAG)
    combined = _run(module, x, SELECTOR_MASK)
    torch.cuda.synchronize()
    _assert_reference(original, expected)
    _assert_reference(flagged, expected)
    _assert_reference(combined, expected)
    assert torch.equal(flagged, original)
    assert torch.equal(combined, original)


@pytest.mark.parametrize("batch_size,n_in_features,bitwidth,group_size,dtype", [
    (8, 256, 2, 128, torch.float16),
    (8, 512, 8, 32, torch.bfloat16),
    (16, 768, 3, 128, torch.float16),
    (16, 1024, 4, 32, torch.bfloat16),
    (16, 1280, 6, -1, torch.bfloat16),
    (16, 1536, 8, 32, torch.float16),
    (16, 2304, 6, 128, torch.bfloat16),
    (16, 2560, 3, -1, torch.float16),
])
@torch.inference_mode()
def test_v4_stage_fingerprints(batch_size, n_in_features, bitwidth, group_size, dtype):
    n_out_features = 128
    rows = torch.arange(n_out_features)[:, None]
    cols = torch.arange(n_in_features)[None, :]
    midpoint = 1 << (bitwidth - 1)
    levels = 1 << bitwidth
    qweights = (rows * 3 + (cols // 512) * 5 + (cols // 32) * 3 + cols) % levels
    qweights = torch.where(qweights == midpoint, (qweights + 1) % levels, qweights).to(torch.uint8)
    gs = n_in_features if group_size == -1 else group_size
    groups = torch.arange(n_in_features // gs)[None, :]
    # The stage contribution must not cancel the group advance for group_size=32.
    exponents = -9 + ((rows + groups * 3 + groups * gs // 512) % 5)
    scales = torch.pow(2.0, exponents.float()).to(dtype)
    module = MatGPTQLinear(qweights, scales, bitwidth, group_size).cuda().eval()
    probes = sorted({
        i for i in [0, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512,
                    767, 768, 1023, 1024, n_in_features - 1]
        if i < n_in_features
    })
    for start in range(0, len(probes), batch_size):
        x = torch.zeros(batch_size, n_in_features, dtype=dtype, device="cuda")
        for row, col in enumerate(probes[start:start + batch_size]):
            x[row, col] = 0.5 if row % 2 else 1.0
        expected = _reference(x, qweights, scales, bitwidth, group_size)
        v3 = _run(module, x, V3_FLAG)
        v4 = _run(module, x, V4_FLAG)
        torch.cuda.synchronize()
        _assert_reference(v3, expected)
        _assert_reference(v4, expected)
        assert torch.equal(v4, v3)
