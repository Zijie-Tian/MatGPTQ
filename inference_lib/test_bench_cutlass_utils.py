"""CPU-only tests: GPU process discovery is mocked and no CUDA calls are made."""

import csv
import json
import math
import os
from pathlib import Path
import sys

if Path(sys.prefix).resolve() != Path("/mnt/raid/tzj/anaconda3/envs/matgptq").resolve():
    raise RuntimeError("Benchmark tests require the existing Conda environment matgptq")

import pytest

from inference_lib import bench_cutlass_matgptq as bench
from inference_lib.cutlass_backend import pack_int4


UUID = "GPU-test-selected"


def mock_gpu(monkeypatch, pids=(), uuid=UUID, utilization="0 %"):
    processes = "".join(
        f"<process_info><pid>{pid}</pid><process_name>resident</process_name>"
        "<type>C</type><used_memory>1024 MiB</used_memory></process_info>"
        for pid in pids
    )
    xml = (f"<nvidia_smi_log><gpu><uuid>{uuid}</uuid>"
           f"<utilization><gpu_util>{utilization}</gpu_util><memory_util>1 %</memory_util></utilization>"
           "<fb_memory_usage><used>2048 MiB</used><free>22528 MiB</free></fb_memory_usage>"
           f"<processes>{processes}</processes></gpu></nvidia_smi_log>")
    monkeypatch.setattr(bench, "command", lambda *args: {"returncode": 0, "stdout": xml, "stderr": ""})


def strict_json(text):
    def reject_constant(value):
        raise AssertionError(f"Non-standard JSON constant: {value}")
    return json.loads(text, parse_constant=reject_constant)


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
def test_checkpoint_nonfinite_failure_is_strict_json(tmp_path, nonfinite):
    payload = {"metadata": {"status": "failed", "nested": (nonfinite,)},
               "results": [{"finite": False, "max_abs": nonfinite,
                            "correctness": {"correct": False, "finite": False, "relative_l2": nonfinite},
                            "raw_samples_us": [1.25, nonfinite]}]}
    bench.checkpoint(tmp_path, "failure", payload)
    saved = strict_json((tmp_path / "failure.json").read_text())
    assert saved["metadata"]["nested"] == [None]
    row = saved["results"][0]
    assert row["finite"] is False
    assert row["max_abs"] is None
    assert row["correctness"] == {"correct": False, "finite": False, "relative_l2": None}
    assert row["raw_samples_us"] == [1.25, None]
    # Sanitation is an output transformation, not mutation of the raw evidence.
    assert not math.isfinite(payload["results"][0]["max_abs"])
    with (tmp_path / "failure.csv").open(newline="") as handle:
        csv_row = next(csv.DictReader(handle))
    assert csv_row["max_abs"] == ""
    assert strict_json(csv_row["raw_samples_us"]) == [1.25, None]
    assert strict_json(csv_row["correctness"])["finite"] is False


def test_default_mode_rejects_foreign_pid(monkeypatch):
    mock_gpu(monkeypatch, [3166501])
    checks = {}
    with pytest.raises(RuntimeError, match="Unapproved GPU processes"):
        bench.check_gpu(UUID, "before CUDA initialization", checks)
    assert checks["resident_allowlist"] == []
    assert checks["foreign_process_observed"]["processes"][0]["pid"] == 3166501


def test_default_mode_allows_only_own_process(monkeypatch):
    mock_gpu(monkeypatch, [os.getpid()])
    checks = {}
    bench.check_gpu(UUID, "before CUDA initialization", checks)
    assert checks["baseline_resident_processes"] == []
    assert checks["first"]["gpu_utilization"] == "0 %"


def test_shared_mode_freezes_initial_residents_and_records_telemetry(monkeypatch):
    mock_gpu(monkeypatch, [3166501, 3166530])
    checks = {}
    bench.check_gpu(UUID, "before CUDA initialization", checks, allow_resident_processes=True)
    assert checks["resident_allowlist"] == [3166501, 3166530]
    mock_gpu(monkeypatch, [3166530, os.getpid()], utilization="3 %")
    bench.check_gpu(UUID, "before timing round 0", checks, allow_resident_processes=True)
    assert checks["resident_allowlist"] == [3166501, 3166530]
    assert checks["first"]["gpu_utilization"] == "0 %"
    assert checks["last"]["gpu_utilization"] == "3 %"
    assert checks["last"]["memory_used"] == "2048 MiB"
    assert checks["last"]["memory_free"] == "22528 MiB"
    assert len(checks["snapshots"]) == checks["count"] == 2


def test_shared_mode_rejects_new_foreign_pid(monkeypatch):
    mock_gpu(monkeypatch, [3166501])
    checks = {}
    bench.check_gpu(UUID, "before CUDA initialization", checks, allow_resident_processes=True)
    mock_gpu(monkeypatch, [3166501, 999999])
    with pytest.raises(RuntimeError, match="999999"):
        bench.check_gpu(UUID, "after timing round 0", checks, allow_resident_processes=True)
    assert checks["resident_allowlist"] == [3166501]
    assert checks["foreign_process_observed"]["stage"] == "after timing round 0"


def test_shared_mode_cannot_initialize_after_cuda(monkeypatch):
    mock_gpu(monkeypatch, [3166501])
    with pytest.raises(RuntimeError, match="before CUDA initialization"):
        bench.check_gpu(UUID, "before timing round 0", {}, allow_resident_processes=True)


def test_sharing_mode_cannot_change_after_initial_check(monkeypatch):
    mock_gpu(monkeypatch)
    checks = {}
    bench.check_gpu(UUID, "before CUDA initialization", checks)
    with pytest.raises(RuntimeError, match="cannot change"):
        bench.check_gpu(UUID, "before timing round 0", checks, allow_resident_processes=True)


def test_wrong_uuid_is_rejected_before_allowlisting(monkeypatch):
    mock_gpu(monkeypatch, [3166501], uuid="GPU-other")
    checks = {}
    with pytest.raises(RuntimeError, match="unexpected device identity"):
        bench.check_gpu(UUID, "before CUDA initialization", checks, allow_resident_processes=True)
    assert "resident_allowlist" not in checks


@pytest.mark.parametrize("fraction,expected", [(0, 1), (0.1, 1.6), (0.5, 4), (0.9, 6.4), (1, 7)])
def test_quantile_linear_interpolation(fraction, expected):
    assert bench.quantile([7, 1, 5, 3], fraction) == pytest.approx(expected)


def test_quantile_single_sample():
    assert bench.quantile([2.5], 0.1) == 2.5


@pytest.fixture
def throttled_guard(monkeypatch):
    now = [100.0]
    queried = []
    checks = {}
    monkeypatch.setattr(bench, "check_gpu",
                        lambda uuid, stage, checks, **kwargs: queried.append(stage))
    guard = bench.make_gpu_guard(UUID, checks, clock=lambda: now[0])
    return guard, now, queried, checks


def test_throttled_guard_initial_call_queries(throttled_guard):
    guard, _, queried, checks = throttled_guard
    guard("before CUDA initialization")
    assert queried == ["before CUDA initialization"]
    assert checks["skipped_guard_calls"] == 0


def test_throttled_guard_skips_inside_interval(throttled_guard):
    guard, now, queried, checks = throttled_guard
    guard("before CUDA initialization")
    now[0] += 0.5
    guard("before timing round 0")
    assert len(queried) == 1
    assert checks["guard_calls"] == 2
    assert checks["skipped_guard_calls"] == 1


def test_throttled_guard_queries_after_interval(throttled_guard):
    guard, now, queried, checks = throttled_guard
    guard("before CUDA initialization")
    now[0] += 1.0
    guard("before timing round 0")
    assert queried == ["before CUDA initialization", "before timing round 0"]
    assert checks["skipped_guard_calls"] == 0


def test_throttled_guard_forces_final_query(throttled_guard):
    guard, now, queried, checks = throttled_guard
    guard("before CUDA initialization")
    now[0] += 0.01
    guard("after all benchmarks")
    assert queried == ["before CUDA initialization", "after all benchmarks"]
    assert checks["skipped_guard_calls"] == 0


@pytest.mark.parametrize(
    "batch_count,m,k,n,expected",
    [
        (1, 512, 4096, 4096, 17_179_869_184),
        (8, 512, 4096, 4096, 137_438_953_472),
        (32, 512, 4096, 4096, 549_755_813_888),
        (3, 5, 7, 11, 2310),
    ],
)
def test_nominal_ops_keeps_batch_count_separate_from_matrix_m(batch_count, m, k, n, expected):
    assert bench.nominal_ops(batch_count, m, k, n) == expected


@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, None, "8"])
def test_nominal_ops_rejects_nonpositive_or_noninteger_dimensions(position, invalid):
    dimensions = [8, 512, 4096, 4096]
    dimensions[position] = invalid
    with pytest.raises(ValueError):
        bench.nominal_ops(*dimensions)


@pytest.mark.parametrize("batch_count", [1, 8, 32])
@pytest.mark.parametrize("weight_mode", ["independent", "shared"])
def test_weight_storage_counts_distinct_weights_not_gemm_calls(batch_count, weight_mode):
    expected = batch_count if weight_mode == "independent" else 1
    assert bench.weight_storage_count(batch_count, weight_mode) == expected


@pytest.mark.parametrize("weight_mode", ["", "batched", None])
def test_weight_storage_rejects_unknown_mode(weight_mode):
    with pytest.raises(ValueError):
        bench.weight_storage_count(8, weight_mode)


@pytest.mark.parametrize("batch_count", [0, -1, True])
def test_weight_storage_rejects_invalid_count(batch_count):
    with pytest.raises(ValueError):
        bench.weight_storage_count(batch_count, "shared")


@pytest.mark.parametrize("batch_count", [1, 8, 32])
@pytest.mark.parametrize("per_gemm_us", [0, 2.5, 125.25])
def test_amortized_latency_is_total_divided_by_count(batch_count, per_gemm_us):
    total_us = per_gemm_us * batch_count
    assert bench.amortized_per_gemm_us(total_us, batch_count) == pytest.approx(per_gemm_us)


def test_total_and_amortized_latency_give_the_same_nominal_throughput():
    total_us, count, m, k, n = 3200.0, 32, 512, 4096, 4096
    aggregate = bench.nominal_ops(count, m, k, n) / (total_us * 1e6)
    amortized = bench.nominal_ops(1, m, k, n) / (bench.amortized_per_gemm_us(total_us, count) * 1e6)
    assert aggregate == pytest.approx(171.79869184)
    assert amortized == pytest.approx(171.79869184)


@pytest.mark.parametrize("total_us", [-1, float("inf"), -float("inf"), float("nan"), True, "1"])
def test_amortized_latency_rejects_invalid_time(total_us):
    with pytest.raises(ValueError):
        bench.amortized_per_gemm_us(total_us, 8)


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_amortized_latency_rejects_invalid_count(count):
    with pytest.raises(ValueError):
        bench.amortized_per_gemm_us(10, count)


@pytest.mark.parametrize(
    "supported,unsupported",
    [(1, 3), (2, 5), (4, 6), (8, 7), (16, 9), (32, 17), (512, 511), (512, 513)],
)
def test_shape_checks_matgptq_dispatch_boundaries(supported, unsupported):
    counts = [1, 8, 32]
    assert bench.validate_benchmark_shape(counts, supported, 4096, 4096) is None
    assert counts == [1, 8, 32]
    with pytest.raises(ValueError, match="MatGPTQ"):
        bench.validate_benchmark_shape(counts, unsupported, 4096, 4096)


@pytest.mark.parametrize("counts", [[], [1, 1], [1, 8, 1], [0], [-1], [True], [1.5]])
def test_shape_rejects_empty_duplicate_or_invalid_batch_counts(counts):
    with pytest.raises(ValueError):
        bench.validate_benchmark_shape(counts, 512, 4096, 4096)


@pytest.mark.parametrize(
    "m,k,n",
    [(0, 4096, 4096), (512, 0, 4096), (512, 4096, 0), (512, 4095, 4096), (512, 4096, 4095)],
)
def test_shape_rejects_invalid_matrix_dimensions(m, k, n):
    with pytest.raises(ValueError):
        bench.validate_benchmark_shape([1, 8, 32], m, k, n)


@pytest.mark.parametrize("k,n", [(1023, 128), (1024, 127)])
def test_shape_checks_common_backend_alignment(k, n):
    counts = [2]
    assert bench.validate_benchmark_shape(counts, 16, 1024, 128) is None
    assert counts == [2]
    with pytest.raises(ValueError, match="divisible"):
        bench.validate_benchmark_shape(counts, 16, k, n)


@pytest.fixture(scope="module")
def torch():
    import torch as torch_module

    return torch_module


@pytest.mark.parametrize(
    "logical,expected",
    [
        ([[-8, 7, -1, 0, 1, -2, -7, 6]], [[0x78, 0x0F, 0xE1, 0x69]]),
        ([list(range(-8, 8))], [[0x98, 0xBA, 0xDC, 0xFE, 0x10, 0x32, 0x54, 0x76]]),
        ([[0, -8, -1, 7, 1, -2, -6, -7]], [[0x80, 0x7F, 0xE1, 0x9A]]),
    ],
)
def test_pack_int4_known_bytes(torch, logical, expected):
    result = pack_int4(torch.tensor(logical, dtype=torch.int8))
    assert result.dtype == torch.uint8 and result.device.type == "cpu"
    assert result.is_contiguous()
    assert torch.equal(result, torch.tensor(expected, dtype=torch.uint8))


def test_pack_int4_covers_all_bytes_with_independent_signed_reference(torch):
    packed = torch.arange(256, dtype=torch.int16).to(torch.uint8).reshape(16, 16)
    logical = [
        [nibble if nibble < 8 else nibble - 16
         for byte in range(offset, offset + 16) for nibble in (byte % 16, byte // 16)]
        for offset in range(0, 256, 16)
    ]
    assert torch.equal(pack_int4(torch.tensor(logical, dtype=torch.int8)), packed)


def test_pack_int4_accepts_noncontiguous_logical_values(torch):
    logical = torch.arange(-8, 8, dtype=torch.int8).reshape(2, 8)[:, ::2]
    assert not logical.is_contiguous()
    result = pack_int4(logical)
    assert result.is_contiguous()
    assert torch.equal(result, torch.tensor([[0xA8, 0xEC], [0x20, 0x64]], dtype=torch.uint8))


@pytest.mark.parametrize(
    "invalid", ["not_tensor", "float", "uint8", "rank1", "rank3", "odd_k", "zero_k", "zero_rows", "below", "above"]
)
def test_pack_int4_rejects_invalid_values(torch, invalid):
    logical = torch.zeros((1, 4), dtype=torch.int8)
    error = ValueError
    if invalid == "not_tensor":
        logical = [[0, 0]]
        error = TypeError
    elif invalid in ("float", "uint8"):
        logical = logical.to(torch.float32 if invalid == "float" else torch.uint8)
        error = TypeError
    elif invalid == "rank1":
        logical = logical.flatten()
    elif invalid == "rank3":
        logical = logical.unsqueeze(0)
    elif invalid == "odd_k":
        logical = logical[:, :3]
    elif invalid == "zero_k":
        logical = logical[:, :0]
    elif invalid == "zero_rows":
        logical = logical[:0]
    elif invalid == "below":
        logical[0, 0] = -9
    elif invalid == "above":
        logical[0, 0] = 8
    with pytest.raises(error):
        pack_int4(logical)


def test_check_int32_rejects_errors_hidden_by_fp16_rounding(torch):
    actual = torch.tensor([[2048, -2048]], dtype=torch.int32)
    reference = torch.tensor([[2049, -2049]], dtype=torch.int32)
    assert torch.equal(actual.half(), reference.half())
    assert bench.check_int32(actual, reference) == {
        "correct": False, "dtype": "torch.int32", "shape": [1, 2],
        "exact_int32_required": True, "mismatches": 2, "max_abs_integer_error": 1,
    }
    assert bench.check_int32(reference, reference)["correct"] is True


def test_check_int32_reports_overflow_safe_errors_dtype_and_shape(torch):
    actual = torch.tensor([[-2_147_483_648]], dtype=torch.int32)
    reference = torch.tensor([[2_147_483_647]], dtype=torch.int32)
    result = bench.check_int32(actual, reference)
    assert result["mismatches"] == 1
    assert result["max_abs_integer_error"] == 4_294_967_295
    assert result["correct"] is False

    same_values_wrong_dtype = bench.check_int32(reference.to(torch.int64), reference)
    assert same_values_wrong_dtype["correct"] is False
    assert same_values_wrong_dtype["mismatches"] == 0
    assert same_values_wrong_dtype["dtype"] == "torch.int64"

    wrong_shape = bench.check_int32(actual.flatten(), reference)
    assert wrong_shape["correct"] is False
    assert wrong_shape["shape"] == [1]
    assert wrong_shape["mismatches"] is None
    assert wrong_shape["max_abs_integer_error"] is None


@pytest.mark.parametrize("include_w4a16", [False, True])
def test_write_table_routes_distinct_backend_values(tmp_path, include_w4a16):
    timings = {
        "cutlass_w4a16": 5.5,
        "cutlass_w4a4": 4.5,
        "cutlass_fp16": 3.5,
        "pytorch_fp16": 2.5,
        "matgptq_w4a16": 1.5,
    }
    payload = {
        "metadata": {"cache_mode": "warm", "gpu_sharing_note": "Test only",
                     "include_w4a16": include_w4a16},
        "results": [
            {"backend": name, "batch": 1, "in_features": 128, "out_features": 128,
             "median_us": latency,
             "nominal_tops": 0.125 if name == "cutlass_w4a4" else 1.0,
             "speedup_vs_matgptq": 3.25 if name == "cutlass_w4a4" else 1.0}
            for name, latency in timings.items()
        ],
    }
    bench.write_table(tmp_path, "test", payload)
    lines = (tmp_path / "test_summary.md").read_text().splitlines()
    row = next(line for line in lines if line.startswith("| 1 | 128 | 128 |"))
    values = [float(value.strip()) for value in row.strip("|").split("|")]
    expected = [1, 128, 128, 1.5, 2.5, 3.5, 4.5]
    if include_w4a16:
        expected.append(5.5)
    expected.extend([0.125, 3.25])
    assert values == pytest.approx(expected)
