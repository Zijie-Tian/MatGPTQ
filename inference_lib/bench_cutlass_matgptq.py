"""Matched-input MatGPTQ/CUTLASS benchmarks: dense, int4, or serial-batch.

Run with python -m inference_lib.bench_cutlass_matgptq <scenario>. Importing
this module does not load Torch, initialize CUDA, or build extensions. Packing,
transfers and tile tuning are untimed; fused dequantization stays inside GEMM.
"""

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from inference_lib.cutlass_backend import pack_int4


sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
PREFIX = Path("/mnt/raid/tzj/anaconda3/envs/matgptq")
RAID = Path("/mnt/raid/tzj")
BITS = [2, 3, 4, 6, 8]
BATCHES = [1, 8, 32]
INPUTS = [1024, 2048, 4096, 8192, 16384]
GROUP_SIZE = 128
FLUSH_BYTES = 256 * 1024 * 1024
RTOL, ATOL, REL_L2_LIMIT = 2e-3, 5e-3, 1e-3
CACHE_NOTES = {
    "warm": "Repeated-weight multi-forward CUDA Graph replay; possible L2 reuse; no cache sweep.",
    "flushed": "Before each sample, zero a preallocated 256 MiB uint8 buffer outside a one-forward graph. "
               "Ordinary events surround its replay, excluding the sweep. Single-replay/event-boundary "
               "overhead is not amortized like warm mode, and CPU submission gaps remain possible. "
               "Differences between modes are not purely cache effects; the sweep is not proof of all cache misses.",
}


def command(*args):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    return {"returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_gpu(uuid, stage, checks, *, allow_resident_processes=False):
    """Poll PIDs; explicit shared mode freezes only the pre-CUDA resident set."""
    response = command("nvidia-smi", "-i", uuid, "-q", "-x")
    if response["returncode"]:
        raise RuntimeError(f"GPU occupancy query failed at {stage}: {response}")
    root = ET.fromstring(response["stdout"])
    devices = root.findall("gpu")
    if len(devices) != 1 or devices[0].findtext("uuid") != uuid:
        raise RuntimeError("GPU occupancy query returned an unexpected device identity")
    processes = []
    for node in devices[0].findall("processes/process_info"):
        pid = node.findtext("pid", "").strip()
        if not pid.isdecimal():
            raise RuntimeError(f"Cannot establish GPU process ownership: {pid!r}")
        processes.append({"pid": int(pid), "name": node.findtext("process_name"), "type": node.findtext("type"),
                          "used_memory": node.findtext("used_memory")})
    snapshot = {"stage": stage, "utc": datetime.now(timezone.utc).isoformat(), "processes": processes,
                "gpu_utilization": devices[0].findtext("utilization/gpu_util"),
                "memory_utilization": devices[0].findtext("utilization/memory_util"),
                "memory_used": devices[0].findtext("fb_memory_usage/used"),
                "memory_free": devices[0].findtext("fb_memory_usage/free")}
    checks["count"] = checks.get("count", 0) + 1
    checks.setdefault("first", snapshot)
    checks["last"] = snapshot
    checks.setdefault("snapshots", []).append(snapshot)
    foreign = [item for item in processes if item["pid"] != os.getpid()]
    if "resident_allowlist" not in checks:
        if allow_resident_processes and stage != "before CUDA initialization":
            raise RuntimeError("Resident allowlist must be initialized before CUDA initialization")
        checks["allow_resident_processes"] = allow_resident_processes
        checks["baseline_resident_processes"] = foreign
        checks["resident_allowlist"] = [item["pid"] for item in foreign] if allow_resident_processes else []
    elif checks["allow_resident_processes"] != allow_resident_processes:
        raise RuntimeError("GPU sharing mode cannot change after its initial occupancy check")
    unapproved = [item for item in foreign if item["pid"] not in checks["resident_allowlist"]]
    if unapproved:
        checks["foreign_process_observed"] = snapshot
        raise RuntimeError(f"Unapproved GPU processes at {stage}: {unapproved}. No process was killed.")


def make_gpu_guard(uuid, checks, *, allow_resident_processes=False,
                   poll_interval_seconds=1.0, clock=time.monotonic):
    """Throttle untimed occupancy queries; always check startup and completion."""
    last_query_finished = None
    checks["poll_interval_seconds"] = poll_interval_seconds
    checks.setdefault("skipped_guard_calls", 0)
    checks.setdefault("guard_calls", 0)

    def guard(stage):
        nonlocal last_query_finished
        checks["guard_calls"] += 1
        force = stage in ("before CUDA initialization", "after all benchmarks")
        if (not force and last_query_finished is not None
                and clock() - last_query_finished < poll_interval_seconds):
            checks["skipped_guard_calls"] += 1
            return
        check_gpu(uuid, stage, checks, allow_resident_processes=allow_resident_processes)
        last_query_finished = clock()

    return guard


def quantile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def timed_graph(fn, timing, guard, result):
    """Same timing path for all three backends; retain partial raw samples."""
    import torch
    guard("before timing warmup")
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda") if timing["cache_mode"] == "flushed" else None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(timing["warmup"]):
            output = fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(1 if flush is not None else timing["graph_calls"]):
            output = fn()
    torch.cuda.synchronize()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = result["raw_samples_us"] = []
    calls = result["raw_call_samples_us"] = []
    for round_index in range(timing["rounds"]):
        guard(f"before timing round {round_index}")
        if flush is None:
            start.record()
            for _ in range(timing["replays"]):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / (timing["graph_calls"] * timing["replays"]))
        else:
            round_calls = []
            for _ in range(timing["graph_calls"] * timing["replays"]):
                flush.zero_()
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                round_calls.append(start.elapsed_time(end) * 1000)
            calls.append(round_calls)
            samples.append(statistics.mean(round_calls))
        guard(f"after timing round {round_index}")
    result.update(median_us=statistics.median(samples), p10_us=quantile(samples, 0.1), p90_us=quantile(samples, 0.9))
    del graph, output, start, end, stream, flush
    gc.collect()
    torch.cuda.empty_cache()


def correctness(actual, expected):
    import torch
    a, b = actual.float(), expected.float()
    delta = a - b
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    relative = (torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(b).clamp_min(1e-12)).item()
    close = torch.allclose(a, b, atol=ATOL, rtol=RTOL)
    return {"correct": finite and close and relative <= REL_L2_LIMIT, "finite": finite,
            "allclose": close, "max_abs": delta.abs().max().item(), "relative_l2": relative,
            "reference_max_abs": b.abs().max().item()}


def sanitize_json(value):
    """Represent non-finite numeric failure evidence as JSON null, not NaN/Inf."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    return value


def checkpoint(directory, stem, payload):
    # Keep JSON valid even if interrupted while writing a checkpoint.
    safe_payload = sanitize_json(payload)
    temporary = directory / f"{stem}.json.tmp"
    temporary.write_text(json.dumps(safe_payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(directory / f"{stem}.json")
    rows = safe_payload["results"]
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (directory / f"{stem}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value, allow_nan=False) if isinstance(value, (list, dict)) else value
                                 for key, value in row.items()})


def summarize(directory, stem, payload):
    rows = [row for row in payload["results"] if "median_us" in row]
    lines = ["# MatGPTQ / PyTorch / CUTLASS GEMM comparison", "",
             CACHE_NOTES[payload["metadata"]["cache_mode"]], "",
             payload["metadata"].get("shared_gpu_caveat") or "Strict foreign-PID exclusion at recorded occupancy checks (not continuous monitoring).", "",
             "Dense methods receive the same pre-dequantized FP16 weight and input. MatGPTQ dequantizes inside its kernel.",
             "CUTLASS is the best of the recorded candidates under a separate short warm tuning pass, not a library-wide optimum.", "",
             "| B | N | O | Weight bits | Backend | Median µs | p10–p90 µs | Effective TFLOP/s | Speedup vs PyTorch |", "|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for row in sorted(rows, key=lambda r: (r["batch"], r["in_features"], r["bits"], r["backend"])):
        lines.append(f"| {row['batch']} | {row['in_features']} | {row['out_features']} | {row['bits']} | {row['backend']} | "
                     f"{row['median_us']:.3f} | {row['p10_us']:.3f}–{row['p90_us']:.3f} | {row['effective_tflops']:.4f} | "
                     f"{row.get('speedup_vs_pytorch', float('nan')):.3f} |")
    (directory / f"{stem}_summary.md").write_text("\n".join(lines) + "\n")

    os.environ["MPLCONFIGDIR"] = str(directory / "matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fixed_n = 1024 if payload["metadata"]["smoke"] else 4096
    fig, axes = plt.subplots(1, len(BATCHES), figsize=(15, 4.5))
    for ax, batch in zip(axes, BATCHES):
        for backend in ("matgptq", "pytorch", "cutlass"):
            selected = sorted([r for r in rows if r["batch"] == batch and r["in_features"] == fixed_n
                               and r["backend"] == backend], key=lambda r: r["bits"])
            ax.errorbar([r["bits"] for r in selected], [r["median_us"] for r in selected],
                        yerr=[[r["median_us"] - r["p10_us"] for r in selected],
                              [r["p90_us"] - r["median_us"] for r in selected]], marker="o", capsize=3, label=backend)
        ax.set(title=f"B={batch}, N={fixed_n}, O={payload['metadata']['out_features']}", xlabel="Weight bits", ylabel="Latency (µs)")
        ax.set_xticks(BITS)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"{payload['metadata']['cache_mode']} — same input and dequantized weight; sampled CUTLASS tuning")
    fig.tight_layout()
    for extension in ("png", "svg"):
        fig.savefig(directory / f"{stem}_latency_vs_bits.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def source_metadata(package, linear, extension):
    extension_path = Path(extension.__file__).resolve()
    if not extension_path.is_relative_to(PREFIX.resolve()):
        raise RuntimeError(f"MatGPTQ binary must be installed in the required environment: {extension_path}")
    comparisons = []
    for imported, relative in ((package.__file__, "__init__.py"), (linear.__file__, "matgptq_linear.py")):
        installed = Path(imported).resolve()
        local = REPO / "inference_lib" / "matgptq_cuda" / relative
        comparison = {"installed": str(installed), "local": str(local),
                      "installed_sha256": sha256(installed), "local_sha256": sha256(local)}
        comparisons.append(comparison)
        if not installed.is_relative_to(PREFIX.resolve()) or comparison["installed_sha256"] != comparison["local_sha256"]:
            raise RuntimeError(f"Installed MatGPTQ Python source does not match the current repository: {comparison}")
    return {"python_source_comparisons": comparisons, "matgptq_extension": str(extension_path),
            "matgptq_extension_sha256": sha256(extension_path),
            "local_kernel_source_sha256": {str(path.relative_to(REPO)): sha256(path)
                                            for path in sorted((REPO / "inference_lib/matgptq_cuda/csrc").rglob("*")) if path.is_file()},
            "binary_provenance_limit": "Binary hash/path and matching installed Python sources are checked; binary hash alone is not proof of a particular compiler invocation."}


def check_int32(actual, reference):
    """Check the original INT32 result, never its lossy FP16 conversion."""
    import torch
    shape_ok = actual.shape == reference.shape
    return {"correct": actual.dtype == torch.int32 and shape_ok and torch.equal(actual, reference),
            "dtype": str(actual.dtype), "shape": list(actual.shape), "exact_int32_required": True,
            "mismatches": int((actual != reference).sum().item()) if shape_ok else None,
            "max_abs_integer_error": int((actual.to(torch.int64) - reference.to(torch.int64)).abs().max().item()) if shape_ok else None}


def nominal_ops(batch_count, m, k, n):
    """Two logical arithmetic operations per MAC across independent GEMMs."""
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in (batch_count, m, k, n)):
        raise ValueError("batch_count, M, K and N must be positive integers")
    return 2 * batch_count * m * k * n


def amortized_per_gemm_us(total_us, batch_count):
    """Return batch-total/count, not a separately measured single-GEMM latency."""
    nominal_ops(batch_count, 1, 1, 1)
    if (isinstance(total_us, bool) or not isinstance(total_us, (int, float))
            or not math.isfinite(total_us) or total_us < 0):
        raise ValueError("total_us must be finite and nonnegative")
    return total_us / batch_count


def validate_benchmark_shape(batch_counts, m, k, n):
    if not batch_counts:
        raise ValueError("batch_counts must be nonempty")
    for count in batch_counts:
        nominal_ops(count, m, k, n)
    if len(set(batch_counts)) != len(batch_counts):
        raise ValueError("batch_counts must not contain duplicates")
    if m not in (1, 2, 4) and (m < 8 or m % 8):
        raise ValueError("The unchanged MatGPTQ kernel requires M in {1,2,4} or a multiple of 8")
    if k % GROUP_SIZE or n % 16:
        raise ValueError("This common-backend benchmark requires K divisible by 128 and N divisible by 16")


def weight_storage_count(batch_count, weight_mode):
    """Number of physical weight bundles, not logical broadcast occurrences."""
    nominal_ops(batch_count, 1, 1, 1)
    if weight_mode not in ("independent", "shared"):
        raise ValueError("weight_mode must be independent or shared")
    return batch_count if weight_mode == "independent" else 1


BACKENDS = ["matgptq_w4a16", "pytorch_fp16", "cutlass_fp16", "cutlass_w4a4", "cutlass_w4a16"]


def write_table(directory, stem, payload):
    names = ["matgptq_w4a16", "pytorch_fp16", "cutlass_fp16", "cutlass_w4a4"]
    labels = ["MatGPTQ µs", "PyTorch FP16 µs", "CUTLASS FP16 µs", "CUTLASS W4A4 µs"]
    if payload["metadata"].get("include_w4a16", False):
        names.append("cutlass_w4a16")
        labels.append("CUTLASS fused W4A16 µs")
    cases = {}
    for row in payload["results"]:
        if "median_us" in row:
            cases.setdefault((row["batch"], row["in_features"], row["out_features"]), {})[row["backend"]] = row
    lines = ["# Synthetic signed-INT4 benchmark", "", CACHE_NOTES[payload["metadata"]["cache_mode"]], "",
             payload["metadata"]["gpu_sharing_note"], "",
             "All backends multiply identical integer-valued logical inputs/weights. This does not evaluate activation-quantization quality.",
             "W4A4 stores both operands in packed INT4 and writes INT32; the other methods write FP16. Preparation is excluded; MatGPTQ and optional fused W4A16 dequantize inside their kernels.",
             "Nominal TOP/s counts two operations per logical MAC. W4A4 reports integer TOP/s, not TFLOP/s.", "",
             "| B | K | O | " + " | ".join(labels) + " | W4A4 integer TOP/s | W4A4 speedup vs MatGPTQ |",
             "|" + "---:|" * (len(names) + 5)]
    if payload["metadata"].get("include_w4a16", False):
        lines[0:0] = ["W4A16 is a project-owned CUTLASS warp-MMA fused reference with a fixed, single-buffer synchronous tile; it is not an upstream tuned device GEMM.", ""]
    for (batch, k, output), rows in sorted(cases.items()):
        if not all(name in rows for name in names):
            continue
        latencies = " | ".join(f"{rows[name]['median_us']:.3f}" for name in names)
        lines.append(f"| {batch} | {k} | {output} | {latencies} | {rows['cutlass_w4a4']['nominal_tops']:.4f} | "
                     f"{rows['cutlass_w4a4']['speedup_vs_matgptq']:.3f} |")
    (directory / f"{stem}_summary.md").write_text("\n".join(lines) + "\n")


def write_summary(directory, stem, payload):
    rows = {count: {} for count in payload["metadata"]["batch_counts"]}
    for row in payload["results"]:
        if "total_batch_us" in row:
            rows[row["batch_count"]][row["backend"]] = row
    lines = ["# GEMMs executed as a serial loop", "",
             "Each cell is total batch µs / amortized µs per GEMM. The latter is division, not an independently measured single-GEMM latency.",
             f"Weight mode: {payload['metadata']['weight_mode']}. Each problem has independent A; all backends use the same per-problem loop on one stream. No native grouped/batched kernel, flattening, or torch.bmm is used.",
             "CUTLASS-based W4A16 is an untuned project-owned fused warp-MMA reference, not an optimized upstream weight-only device GEMM.",
             payload["metadata"]["gpu_sharing_note"], payload["metadata"]["cache_note"], "",
             "| batch_count | M | K | N | " + " | ".join(BACKENDS) + " |",
             "|" + "---:|" * (len(BACKENDS) + 4)]
    for count, group in rows.items():
        if not all(name in group for name in BACKENDS):
            continue
        values = " | ".join(f"{group[name]['total_batch_us']:.3f} / {group[name]['per_gemm_us']:.3f}" for name in BACKENDS)
        meta = payload["metadata"]
        lines.append(f"| {count} | {meta['m']} | {meta['k']} | {meta['n']} | {values} |")
    (directory / f"{stem}_summary.md").write_text("\n".join(lines) + "\n")


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--gpu-index", required=True, type=int, help="User-authorized physical GPU index")
    common.add_argument("--output-dir", required=True, type=Path, help="New artifact directory below /mnt/raid/tzj")
    common.add_argument("--allow-resident-processes", action="store_true", help="Allow only foreign PIDs present before CUDA initialization")
    common.add_argument("--cache-mode", choices=["warm", "flushed"], default="warm")
    common.add_argument("--smoke", action="store_true")
    common.add_argument("--rounds", type=int, default=7)
    modes = parser.add_subparsers(dest="scenario", required=True)
    for name, seed in (("dense", 20261029), ("int4", 20261030), ("serial-batch", 20261102)):
        mode = modes.add_parser(name, parents=[common])
        serial = name == "serial-batch"
        mode.add_argument("--seed", type=int, default=seed)
        mode.add_argument("--graph-calls", type=int, default=1 if serial else 32,
                          **({} if serial else {"choices": [32, 64]}))
        mode.add_argument("--replays", type=int, default=5 if serial else None)
        mode.add_argument("--warmup", type=int, default=2 if serial else 20)
        if name == "int4":
            mode.add_argument("--include-w4a16", action="store_true", help="Include the fused W4A16 reference")
        if serial:
            mode.add_argument("--batch-counts", nargs="+", type=int, default=[1, 8, 32])
            mode.add_argument("--m", type=int, default=512)
            mode.add_argument("--k", type=int, default=4096)
            mode.add_argument("--n", type=int, default=4096)
            mode.add_argument("--weight-mode", choices=["independent", "shared"], default="independent")
    args = parser.parse_args()
    if __package__ != "inference_lib" or Path(sys.prefix).resolve() != PREFIX.resolve():
        parser.error(f"Use {PREFIX}/bin/python -m inference_lib.bench_cutlass_matgptq")
    if args.replays is None:
        args.replays = 20 if args.cache_mode == "warm" else 1
    if args.gpu_index < 0 or min(args.graph_calls, args.replays, args.rounds, args.warmup) < 1:
        parser.error("GPU index must be nonnegative and timing counts must be positive")
    if args.scenario == "serial-batch":
        if args.smoke:
            args.m, args.k, args.n, args.batch_counts = 16, 1024, 128, [1, 2]
        try:
            validate_benchmark_shape(args.batch_counts, args.m, args.k, args.n)
        except ValueError as error:
            parser.error(str(error))
        suffix = "_serial_batched_" + args.weight_mode + "_"
    else:
        if args.smoke:
            args.replays, args.rounds, args.warmup = min(args.replays, 3), min(args.rounds, 3), min(args.warmup, 5)
        suffix = "_cutlass_" if args.scenario == "dense" else ("_five_backends_" if args.include_w4a16 else "_w4a4_")
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.is_relative_to(RAID.resolve()):
        parser.error("Output directory must be below /mnt/raid/tzj")
    args.stem = ("smoke" if args.smoke else "benchmark") + suffix + args.cache_mode
    if (args.output_dir / f"{args.stem}.json").exists():
        parser.error("Refusing to overwrite existing benchmark evidence")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TMPDIR", str(args.output_dir / "tmp"))
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(RAID / "torch-extensions"))
    for variable in ("TMPDIR", "TORCH_EXTENSIONS_DIR"):
        path = Path(os.environ[variable]).resolve()
        if not path.is_relative_to(RAID.resolve()):
            parser.error(f"{variable} must be under /mnt/raid/tzj")
        path.mkdir(parents=True, exist_ok=True)
    return args


def _make_payload(args):
    timing = {key: getattr(args, key) for key in ("cache_mode", "graph_calls", "replays", "rounds", "warmup")}
    serial = args.scenario == "serial-batch"
    tuning_timing = {"cache_mode": "warm", "graph_calls": 1 if serial else 32,
                     "replays": 3, "rounds": 3, "warmup": 2 if serial else 5}
    inputs, out_features = ([1024], 128) if args.smoke else (INPUTS, 4096)
    metadata = {
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "python": sys.version,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "git_head": command("git", "-C", str(REPO), "rev-parse", "HEAD"),
        "git_status": command("git", "-C", str(REPO), "status", "--short"),
        "submodules": command("git", "-C", str(REPO), "submodule", "status", "--recursive"),
        "cutlass_head": command("git", "-C", str(REPO / "3rdparty/cutlass"), "rev-parse", "HEAD"),
        "group_size": GROUP_SIZE,
        "seed": args.seed,
        "timing": timing,
        "tuning_timing": tuning_timing,
        "cache_mode": args.cache_mode,
        "gpu_process_checks": {},
        "allow_resident_processes": args.allow_resident_processes,
        "poll_interval_seconds": 1.0,
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "driver_sha256": sha256(__file__),
        "scenario": args.scenario,
    }
    if args.scenario == "dense":
        metadata.update({
            "smoke": args.smoke,
            "inputs": inputs,
            "out_features": out_features,
            "batches": BATCHES,
            "bits": BITS,
            "dtype": "float16",
            "cache_note": CACHE_NOTES[args.cache_mode],
            "gpu_access_mode": "shared_residents" if args.allow_resident_processes else "strict_foreign_pid_exclusion",
            "shared_gpu_caveat": "Shared GPU: pre-existing resident PIDs are explicitly permitted. Their activity may overlap measurements or occur between utilization samples. Results are not exclusive-GPU measurements; no resident process is killed."
                                          if args.allow_resident_processes else None,
            "process_check_limit": "Untimed occupancy guard calls are throttled to at most one ordinary query per second after the previous query completes; startup and final checks are forced. Skipped guard calls are recorded. Monitoring is not continuous: transient processes or resident activity between polls may escape detection. External pmon monitoring, if supplied, is separate evidence.",
            "captured_forwards_per_graph": timing["graph_calls"] if args.cache_mode == "warm" else 1,
            "timed_calls_per_round": timing["graph_calls"] * timing["replays"],
            "scale_levels": [2 ** -9, 2 ** -8, 2 ** -7],
            "scale_rule": "Uniform independent selection per (output row, input group)",
            "correctness_formula": "scale * (q - 2**(bits-1)) * 2**(8-bits)",
            "correctness_tolerance": {"rtol": RTOL, "atol": ATOL, "relative_l2_max": REL_L2_LIMIT},
            "comparison_scope": "Same x and per-bit weight_dq for PyTorch/CUTLASS; corresponding q/scales for MatGPTQ. Dense dequantization, packing, transfers and tuning excluded; MatGPTQ on-the-fly dequantization included.",
            "statistics": "median/p10/p90 of timing-round mean microseconds per forward; effective TFLOP/s = 2*B*N*O/(median_us*1e6), not a hardware instruction count",
            "selection_scope": "Best measured candidate in the reported short warm sweep, once per (B,N,O), then reused for every bit-width; not all CUTLASS kernels and not tuned separately for flushed mode.",
        })
    elif args.scenario == "int4":
        metadata.update({
            "inputs": inputs,
            "batches": BATCHES,
            "out_features": out_features,
            "weight_bits": 4,
            "include_w4a16": args.include_w4a16,
            "cutlass_w4a16_scales": "All ones, so signed nibble * scale = original w" if args.include_w4a16 else None,
            "cutlass_w4a16_implementation": "Project-owned CUTLASS warp-MMA fused reference: CTA16x64x32, four warps, aligned 32-bit packed-word loads with scalar fallback, single-buffer synchronous staging, FP32 accumulation; not an upstream tuned device GEMM. No full global FP16 weight expansion."
                                                     if args.include_w4a16 else None,
            "cache_note": CACHE_NOTES[args.cache_mode],
            "gpu_sharing_note": "Shared GPU: only startup resident PIDs are allowed; they may execute between samples. These are not exclusive-GPU results."
                                         if args.allow_resident_processes else "Strict foreign-PID exclusion at occupancy checks; monitoring is not continuous.",
            "process_check_limit": "One-second throttled untimed queries; first/final checks forced. Transient interference between checks may escape detection.",
            "captured_forwards_per_graph": timing["graph_calls"] if args.cache_mode == "warm" else 1,
            "timed_calls_per_round": timing["graph_calls"] * timing["replays"],
            "data_semantics": "Independent uniform signed integers in [-8,7]. FP16 inputs equal those integers exactly. This synthetic case says nothing about quantizing real activations/model quality.",
            "matgptq_formula": "q=w+8, scale=1/16, bits=4: scale*(q-8)*2^(8-4) = w",
            "int4_packing": "Contiguous uint8 [rows,K/2]; even K index in low nibble, odd in high; signed two's complement",
            "reference": "GPU FP64 F.linear on original logical integers, verified integral and converted to INT32; W4A4 checked exactly before any FP16 conversion. Floating outputs checked against reference.half().",
            "float_tolerances": {"rtol": RTOL, "atol": ATOL, "relative_l2_max": REL_L2_LIMIT},
            "timed_scope": "Packing, transfers, FP16 preparation, references and tuning excluded. MatGPTQ and optional fused CUTLASS W4A16 on-the-fly dequantization included. W4A4 writes INT32 while others write FP16; output bandwidth is therefore not identical.",
            "throughput": "Nominal TOP/s=2*B*K*O/(median_us*1e6) for all methods; W4A4 is integer TOP/s, floating methods additionally report effective TFLOP/s.",
            "selection_scope": "CUTLASS FP16 best measured exposed candidate per shape under independent short warm tuning, not a library-wide optimum; W4A4 uses one fixed tile.",
        })
    else:
        metadata.update({
            "batch_counts": args.batch_counts,
            "m": args.m,
            "k": args.k,
            "n": args.n,
            "weight_mode": args.weight_mode,
            "shape_validation_limit": "CLI checks common alignment constraints only, not universal old-kernel correctness. The smoke uses previously exercised K1024; this experiment targets K4096. Every matrix is numerically validated before timing.",
            "backends": BACKENDS,
            "cache_note": "Repeated complete serial-batch CUDA Graph replay. Each graph contains graph_calls batches, and each batch contains batch_count separate 2D GEMM calls. Independent weight sets can exceed L2; warm replay does not imply all matrices are cache-resident."
                                   if args.cache_mode == "warm" else CACHE_NOTES[args.cache_mode],
            "flush_scope": "In flushed mode the 256 MiB sweep occurs before an entire serial batch sample, not before each constituent GEMM.",
            "captured_batches_per_graph": args.graph_calls if args.cache_mode == "warm" else 1,
            "measured_batches_per_round": args.graph_calls * args.replays,
            "batch_semantics": "Logical A[batch_count,M,K], W[batch_count,N,K], Y[batch_count,M,N] via lists of 2D problems. A allocations are always independent. Independent mode allocates separate W/packedW/scales/Mat modules; shared mode reuses one weight bundle. Every backend, including PyTorch F.linear, loops on one stream: no flattening, native batched/grouped GEMM or torch.bmm.",
            "latency_semantics": "median_us/raw_samples_us measure a complete serial batch; per_gemm_us = total_batch_us/batch_count is only amortized latency.",
            "data_semantics": "Uniform signed INT4 values [-8,7], A independently seeded by problem index. W is independently seeded per problem or shared from index zero, according to weight_mode. Integer-valued FP16 synthetic inputs do not evaluate real activation quantization quality.",
            "seed_rule": "seed + 1009*problem_index; the first problem is identical across batch_counts but has fresh storage, making single-problem tile tuning reusable.",
            "matgptq_formula": "q=w+8, scale=1/16; old W4 dequantization equals w exactly. Fused CUTLASS-based W4A16 scales=1.",
            "reference": "Each matrix independently uses GPU FP64 F.linear, verified exactly integral then converted to INT32. W4A4 compares raw INT32; floating outputs compare its FP16 conversion.",
            "float_tolerances": {"rtol": RTOL, "atol": ATOL, "relative_l2_max": REL_L2_LIMIT},
            "timed_scope": "Packing, transfer, FP16 preparation, reference and tuning excluded; MatGPTQ/fused W4A16 dequantization included. Every measured callable returns the list of that batch's outputs.",
            "throughput": "2*batch_count*M*N*K/(total_batch_us*1e6) nominal TOP/s; integer TOP/s for W4A4 and effective TFLOP/s for floating methods. INT32 outputs have twice the bytes of FP16.",
            "memory_accounting": "Per-row operand bytes count that backend's unique physical inputs/weights/scales; shared weights count once. These are not process peak allocation measurements: the harness retains representations for all backends during each batch_count case.",
            "fp16_tuning_scope": "All exposed tiles are checked/timed on only the first matrix once; the selected tile is reused for all batch_counts. Not a library-wide optimum or batch-specific tuning.",
            "fused_reference_limit": "Project-owned fixed-tile, synchronous single-buffer CUTLASS warp-MMA reference; not an upstream tuned weight-only device GEMM.",
            "gpu_sharing_note": "Shared GPU: startup resident PIDs permitted; results are not exclusive and activity may overlap samples." if args.allow_resident_processes
                                         else "Strict foreign-PID exclusion at sampled checks; not continuous monitoring.",
            "monitor_limit": "Ordinary checks are throttled to one second; first/final checks forced. Transient interference can escape detection; skipped guard calls and telemetry are retained.",
        })
    return {"metadata": metadata, "validation": [], "tuning": [], "results": []}


def _initialize_cuda(args, payload):
    metadata = payload["metadata"]
    selected = command("nvidia-smi", "-i", str(args.gpu_index), "--query-gpu=uuid", "--format=csv,noheader")
    uuid = selected["stdout"]
    if selected["returncode"] or not uuid.startswith("GPU-") or "\n" in uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError(f"Bind CUDA_VISIBLE_DEVICES to physical GPU {args.gpu_index}'s exact UUID: {selected}")
    guard = make_gpu_guard(uuid, metadata["gpu_process_checks"], allow_resident_processes=args.allow_resident_processes)
    guard("before CUDA initialization")
    import torch
    from inference_lib.cutlass_backend import load_cutlass_backend
    package, linear, extension = (importlib.import_module(name) for name in
                                  ("matgptq_cuda", "matgptq_cuda.matgptq_linear", "matgptq_cuda._CUDA"))
    metadata.update(source_metadata(package, linear, extension))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one usable CUDA device must be visible")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    telemetry = ("nvidia-smi", "-i", uuid, "--query-gpu=name,uuid,driver_version,memory.total,pstate,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,power.limit", "--format=csv,noheader")
    metadata.update(torch=torch.__version__, torch_cuda=torch.version.cuda, gpu=props.name,
                    physical_gpu_index=args.gpu_index, physical_gpu_uuid=uuid, cuda_visible_devices=uuid,
                    visible_device_count=1, compute_capability=[props.major, props.minor],
                    total_memory_bytes=props.total_memory, gpu_memory_bytes=props.total_memory,
                    nvidia_smi_before=command(*telemetry))
    precisions = ["fp16"]
    if args.scenario != "dense":
        precisions.append("w4a4")
        if args.scenario == "serial-batch" or args.include_w4a16:
            precisions.append("w4a16")
    guard("before CUTLASS loading")
    backends = {precision: load_cutlass_backend(precision=precision) for precision in precisions}
    names = list(backends["fp16"].tile_names())
    if not names or (args.scenario == "serial-batch" and len(names) != 8):
        raise RuntimeError(f"Unexpected CUTLASS FP16 candidates: {names}")
    metadata["cutlass_fp16_candidates"] = names
    for precision, backend in backends.items():
        path = Path(backend.__file__).resolve()
        if not path.is_relative_to(RAID.resolve()):
            raise RuntimeError(f"CUTLASS extension is outside RAID: {path}")
        record = {"path": str(path), "sha256": sha256(path)}
        ninja = path.parent / "build.ninja"
        if ninja.exists():
            record["build_ninja"] = ninja.read_text()
        metadata[f"cutlass_{precision}_binary"] = record
        if precision != "fp16":
            metadata[f"cutlass_{precision}_tile"] = backend.tile_name()
        if args.scenario == "dense":
            metadata.update(cutlass_extension=str(path), cutlass_extension_sha256=record["sha256"], cutlass_tiles=names,
                            cutlass_loader_sha256=sha256(REPO / "inference_lib/cutlass_backend.py"))
            if ninja.exists():
                metadata["cutlass_build_ninja"] = {"path": str(ninja), "sha256": sha256(ninja), "text": record["build_ninja"]}
    metadata["cutlass_source_sha256"] = {str(path.relative_to(REPO)): sha256(path)
                                       for path in sorted((REPO / "inference_lib/csrc").glob("cutlass*.cu"))}
    metadata["loader_sha256"] = sha256(REPO / "inference_lib/cutlass_backend.py")
    return guard, linear, backends, telemetry


def _tune_fp16(backend, x, weight, tune, timing, guard, save, *, expected=None, validation=None):
    started = time.perf_counter()
    names = list(backend.tile_names())
    for tile_id, tile_name in enumerate(names):
        guard(f"CUTLASS FP16 candidate {tile_name}")
        candidate = {"tile_id": tile_id, "tile_name": tile_name}
        tune["candidates"].append(candidate)
        if expected is not None:
            check = correctness(backend.matmul(x, weight, tile_id), expected)
            if validation is None:
                candidate["correctness"] = check
            else:
                validation.append({"tile_id": tile_id, "tile_name": tile_name, **check})
            save()
            if not check["correct"]:
                raise AssertionError(f"CUTLASS FP16 candidate failed: {candidate}, {check}")
        candidate_started = time.perf_counter()
        timed_graph(lambda t=tile_id: backend.matmul(x, weight, t), timing, guard, candidate)
        candidate["wall_seconds"] = time.perf_counter() - candidate_started
        save()
    tile = min(tune["candidates"], key=lambda row: row["median_us"])["tile_id"]
    tune.update(selected_tile_id=tile, selected_tile_name=names[tile], wall_seconds=time.perf_counter() - started)
    save()
    return tile


def _run_dense(args, payload, guard, linear, backends, save):
    import torch
    import torch.nn.functional as F
    metadata = payload["metadata"]
    inputs, out_features = metadata["inputs"], metadata["out_features"]
    timing, tuning_timing = metadata["timing"], metadata["tuning_timing"]
    backend = backends["fp16"]
    tile_names = list(backend.tile_names())
    with torch.inference_mode():
        for n in inputs:
            for batch in BATCHES:
                torch.manual_seed(args.seed + n + batch)
                x = torch.randn(batch, n, dtype=torch.float16, device="cuda")
                selected_tile = None
                for bit_index, bits in enumerate(BITS):
                    guard(f"setup B={batch},N={n},bits={bits}")
                    q = torch.randint(0, 2 ** bits, (out_features, n), dtype=torch.uint8)
                    levels = torch.tensor([2 ** -9, 2 ** -8, 2 ** -7], dtype=torch.float16)
                    scales = levels[torch.randint(0, 3, (out_features, n // GROUP_SIZE))]
                    module = linear.MatGPTQLinear(q, scales, bits, GROUP_SIZE).cuda().eval()
                    grouped = q.to(torch.int32).unflatten(-1, (-1, GROUP_SIZE))
                    weight = (((grouped - 2 ** (bits - 1)) * scales[..., None]).flatten(-2)
                              * 2 ** (8 - bits)).to(torch.float16).cuda()
                    expected = F.linear(x, weight)
                    validation = {"batch": batch, "in_features": n, "out_features": out_features,
                                  "bits": bits, "matgptq": correctness(module(x), expected), "cutlass": []}
                    payload["validation"].append(validation)
                    save()
                    if not validation["matgptq"]["correct"]:
                        raise AssertionError(f"MatGPTQ correctness failed: {validation}")
                    for tile_id, tile_name in enumerate(tile_names):
                        guard(f"correctness CUTLASS {tile_name}")
                        check = {"tile_id": tile_id, "tile_name": tile_name}
                        check.update(correctness(backend.matmul(x, weight, tile_id), expected))
                        validation["cutlass"].append(check)
                        save()
                        if not check["correct"]:
                            raise AssertionError(f"CUTLASS correctness failed: {check}, shape={validation}")

                    if selected_tile is None:
                        tune = {"batch": batch, "in_features": n, "out_features": out_features,
                                "reference_bits": bits, "candidates": []}
                        payload["tuning"].append(tune)
                        selected_tile = _tune_fp16(backend, x, weight, tune, tuning_timing, guard, save)

                    shared = {"batch": batch, "in_features": n, "out_features": out_features,
                              "bits": bits, "group_size": GROUP_SIZE, "cache_mode": args.cache_mode,
                              "cutlass_tile_id": selected_tile, "cutlass_tile_name": tile_names[selected_tile],
                              "packed_weight_bytes": module.matgptq_qweight.numel() * module.matgptq_qweight.element_size(),
                              "scale_bytes": module.matgptq_scales.numel() * module.matgptq_scales.element_size(),
                              "dense_weight_bytes": weight.numel() * weight.element_size()}
                    functions = {"pytorch": lambda: F.linear(x, weight),
                                 "cutlass": lambda: backend.matmul(x, weight, selected_tile),
                                 "matgptq": lambda: module(x)}
                    order = ["pytorch", "cutlass", "matgptq"]
                    rotation = bit_index % len(order)
                    order = order[rotation:] + order[:rotation]
                    case_rows = {}
                    for name in order:
                        row = {**shared, "backend": name, "timing_order": order,
                               "correctness": (validation["matgptq"] if name == "matgptq" else
                                               validation["cutlass"][selected_tile] if name == "cutlass" else
                                               {"reference": "F.linear on the same x and weight_dq", "finite": bool(torch.isfinite(expected).all())})}
                        payload["results"].append(row)
                        timed_graph(functions[name], timing, guard, row)
                        row["effective_tflops"] = 2 * batch * n * out_features / (row["median_us"] * 1e6)
                        case_rows[name] = row
                        save()
                    for row in case_rows.values():
                        row["speedup_vs_pytorch"] = case_rows["pytorch"]["median_us"] / row["median_us"]
                        row["speedup_vs_cutlass"] = case_rows["cutlass"]["median_us"] / row["median_us"]
                        row["speedup_vs_matgptq"] = case_rows["matgptq"]["median_us"] / row["median_us"]
                    print(f"B={batch} N={n} O={out_features} W{bits} tile={tile_names[selected_tile]}: "
                          + ", ".join(f"{name}={row['median_us']:.3f} us" for name, row in case_rows.items()), flush=True)
                    save()
                    del functions, module, weight, expected, q, scales, grouped
                    gc.collect()
                    torch.cuda.empty_cache()
                del x


def _run_int4(args, payload, guard, linear, backends, save):
    import torch
    import torch.nn.functional as F
    metadata = payload["metadata"]
    inputs, output_features = metadata["inputs"], metadata["out_features"]
    timing, tuning_timing = metadata["timing"], metadata["tuning_timing"]
    fp16, int4, fused = backends["fp16"], backends["w4a4"], backends.get("w4a16")
    names = list(fp16.tile_names())
    with torch.inference_mode():
        for k in inputs:
            for batch in BATCHES:
                guard(f"setup B={batch},K={k}")
                torch.manual_seed(args.seed + k + batch)
                a = torch.randint(-8, 8, (batch, k), dtype=torch.int8)
                w = torch.randint(-8, 8, (output_features, k), dtype=torch.int8)
                packed_a, packed_w = pack_int4(a).cuda(), pack_int4(w).cuda()
                x, weight = a.to(torch.float16).cuda(), w.to(torch.float16).cuda()
                fused_scales = (torch.ones((output_features, k // GROUP_SIZE), dtype=torch.float16, device="cuda")
                                if fused is not None else None)
                module = linear.MatGPTQLinear((w + 8).to(torch.uint8),
                                              torch.full((output_features, k // GROUP_SIZE), 1 / 16, dtype=torch.float16),
                                              4, GROUP_SIZE).cuda().eval()
                reference64 = F.linear(x.double(), weight.double())
                reference = reference64.to(torch.int32)
                if not torch.equal(reference64, reference.double()):
                    raise AssertionError("FP64 reference is not exactly representable as INT32")
                reference_half = reference.half()
                valid = {"batch": batch, "in_features": k, "out_features": output_features,
                         "cutlass_w4a4": check_int32(int4.matmul(packed_a, packed_w), reference),
                         "matgptq_w4a16": correctness(module(x), reference_half),
                         "pytorch_fp16": correctness(F.linear(x, weight), reference_half), "cutlass_fp16_candidates": []}
                checked_backends = ["cutlass_w4a4", "matgptq_w4a16", "pytorch_fp16"]
                if fused is not None:
                    valid["cutlass_w4a16"] = correctness(fused.matmul(x, packed_w, fused_scales, GROUP_SIZE), reference_half)
                    checked_backends.append("cutlass_w4a16")
                payload["validation"].append(valid)
                save()
                if not all(valid[name]["correct"] for name in checked_backends):
                    raise AssertionError(f"Backend correctness failed: {valid}")
                tune = {"batch": batch, "in_features": k, "out_features": output_features, "candidates": []}
                payload["tuning"].append(tune)
                tile = _tune_fp16(fp16, x, weight, tune, tuning_timing, guard, save, expected=reference_half, validation=valid["cutlass_fp16_candidates"])
                functions = {"matgptq_w4a16": lambda: module(x), "pytorch_fp16": lambda: F.linear(x, weight),
                             "cutlass_fp16": lambda: fp16.matmul(x, weight, tile),
                             "cutlass_w4a4": lambda: int4.matmul(packed_a, packed_w)}
                if fused is not None:
                    functions["cutlass_w4a16"] = lambda: fused.matmul(x, packed_w, fused_scales, GROUP_SIZE)
                case_rows = {}
                for name, fn in functions.items():
                    integer = name == "cutlass_w4a4"
                    quantized = name == "matgptq_w4a16"
                    fused_weight = name == "cutlass_w4a16"
                    row = {"backend": name, "batch": batch, "in_features": k, "out_features": output_features,
                           "weight_bits": 4 if integer or quantized or fused_weight else 16, "activation_bits": 4 if integer else 16,
                           "output_dtype": "int32" if integer else "float16", "output_bytes": batch * output_features * (4 if integer else 2),
                           "activation_storage_bytes": packed_a.numel() if integer else x.numel() * 2,
                           "weight_storage_bytes": (packed_w.numel() if integer or fused_weight else module.matgptq_qweight.numel() * 4 if quantized else weight.numel() * 2),
                           "scale_storage_bytes": (module.matgptq_scales.numel() * 2 if quantized else fused_scales.numel() * 2 if fused_weight else 0),
                           "cutlass_fp16_tile": names[tile] if name == "cutlass_fp16" else None,
                           "cutlass_w4a4_tile": int4.tile_name() if integer else None,
                           "cutlass_w4a16_tile": fused.tile_name() if fused_weight else None,
                           "correctness": valid["cutlass_fp16_candidates"][tile] if name == "cutlass_fp16" else valid[name],
                           "nominal_ops": 2 * batch * k * output_features,
                           "throughput_kind": "integer TOP/s" if integer else "floating nominal TOP/s (= effective TFLOP/s)"}
                    payload["results"].append(row)
                    timed_graph(fn, timing, guard, row)
                    row["nominal_tops"] = row["nominal_ops"] / (row["median_us"] * 1e6)
                    if not integer:
                        row["effective_tflops"] = row["nominal_tops"]
                    case_rows[name] = row
                    save()
                for row in case_rows.values():
                    row["speedup_vs_matgptq"] = case_rows["matgptq_w4a16"]["median_us"] / row["median_us"]
                    row["speedup_vs_pytorch"] = case_rows["pytorch_fp16"]["median_us"] / row["median_us"]
                    row["speedup_vs_cutlass_fp16"] = case_rows["cutlass_fp16"]["median_us"] / row["median_us"]
                print(f"B={batch} K={k} O={output_features}: " + ", ".join(f"{name}={row['median_us']:.3f} us" for name, row in case_rows.items()), flush=True)
                save()
                del functions, fn, module, packed_a, packed_w, fused_scales, x, weight, reference64, reference, reference_half, a, w
                gc.collect()
                torch.cuda.empty_cache()


def _run_serial(args, payload, guard, linear, backends, save):
    import torch
    import torch.nn.functional as F
    metadata = payload["metadata"]
    timing, tuning_timing = metadata["timing"], metadata["tuning_timing"]
    fp16, int4, fused = (backends[precision] for precision in ("fp16", "w4a4", "w4a16"))
    names = list(fp16.tile_names())
    tile = None
    with torch.inference_mode():
        for batch_count in args.batch_counts:
            problems, validation_indices = [], []
            weight_bundle = None
            for index in range(batch_count):
                guard(f"prepare batch_count={batch_count}, problem={index}")
                generator = torch.Generator(device="cpu").manual_seed(args.seed + 1009 * index)
                a = torch.randint(-8, 8, (args.m, args.k), dtype=torch.int8, generator=generator)
                if args.weight_mode == "independent" or weight_bundle is None:
                    w = torch.randint(-8, 8, (args.n, args.k), dtype=torch.int8, generator=generator)
                    weight_bundle = {"weight": w.half().cuda(), "packed_weight": pack_int4(w).cuda(),
                                     "scales": torch.ones((args.n, args.k // GROUP_SIZE), dtype=torch.float16, device="cuda"),
                                     "matgptq": linear.MatGPTQLinear((w + 8).to(torch.uint8),
                                                 torch.full((args.n, args.k // GROUP_SIZE), 1 / 16, dtype=torch.float16), 4, GROUP_SIZE).cuda().eval()}
                    del w
                problem = {"x": a.half().cuda(), "packed_x": pack_int4(a).cuda(), **weight_bundle}
                problems.append(problem)
                reference64 = F.linear(problem["x"].double(), problem["weight"].double())
                reference = reference64.to(torch.int32)
                if not torch.equal(reference64, reference.double()):
                    raise AssertionError("FP64 reference cannot be represented exactly in INT32")
                half_ref = reference.half()
                valid = {"batch_count": batch_count, "problem_index": index,
                         "logical_a_shape": [args.m, args.k], "logical_w_shape": [args.n, args.k],
                         "weight_data_ptr": problem["weight"].data_ptr(), "input_data_ptr": problem["x"].data_ptr(),
                         "cutlass_w4a4": check_int32(int4.matmul(problem["packed_x"], problem["packed_weight"]), reference),
                         "matgptq_w4a16": correctness(problem["matgptq"](problem["x"]), half_ref),
                         "pytorch_fp16": correctness(F.linear(problem["x"], problem["weight"]), half_ref),
                         "cutlass_w4a16": correctness(fused.matmul(problem["x"], problem["packed_weight"], problem["scales"], GROUP_SIZE), half_ref)}
                validation_indices.append(len(payload["validation"]))
                payload["validation"].append(valid)
                save()
                if not all(valid[name]["correct"] for name in BACKENDS if name != "cutlass_fp16"):
                    raise AssertionError(f"Correctness failed for batch_count={batch_count}, problem={index}")
                if tile is None:
                    tuning = {"problem_index": index, "batch_count_at_tuning": batch_count, "m": args.m, "k": args.k, "n": args.n, "candidates": []}
                    payload["tuning"].append(tuning)
                    tile = _tune_fp16(fp16, problem["x"], problem["weight"], tuning, tuning_timing, guard, save, expected=half_ref)
                valid["cutlass_fp16"] = correctness(fp16.matmul(problem["x"], problem["weight"], tile), half_ref)
                save()
                if not valid["cutlass_fp16"]["correct"]:
                    raise AssertionError(f"Selected FP16 tile failed on problem {index}")
                # Do not retain large FP64 reference tensors across problems.
                del a, reference64, reference, half_ref, problem
            physical_weights = weight_storage_count(batch_count, args.weight_mode)
            if (len({p["weight"].data_ptr() for p in problems}) != physical_weights
                    or len({p["packed_weight"].data_ptr() for p in problems}) != physical_weights
                    or len({p["scales"].data_ptr() for p in problems}) != physical_weights
                    or len({id(p["matgptq"]) for p in problems}) != physical_weights
                    or len({p["x"].data_ptr() for p in problems}) != batch_count):
                raise AssertionError("Physical input/weight storage does not match the selected sharing mode")
            operators = {"matgptq_w4a16": lambda p: p["matgptq"](p["x"]),
                         "pytorch_fp16": lambda p: F.linear(p["x"], p["weight"]),
                         "cutlass_fp16": lambda p: fp16.matmul(p["x"], p["weight"], tile),
                         "cutlass_w4a4": lambda p: int4.matmul(p["packed_x"], p["packed_weight"]),
                         "cutlass_w4a16": lambda p: fused.matmul(p["x"], p["packed_weight"], p["scales"], GROUP_SIZE)}
            case_rows = {}
            for name, operator in operators.items():
                integer, quantized = name == "cutlass_w4a4", name in ("matgptq_w4a16", "cutlass_w4a16")
                row = {"backend": name, "batch_count": batch_count, "m": args.m, "k": args.k, "n": args.n,
                       "logical_a_shape": [batch_count, args.m, args.k], "logical_w_shape": [batch_count, args.n, args.k],
                       "logical_y_shape": [batch_count, args.m, args.n], "independent_weights": args.weight_mode == "independent",
                       "weight_mode": args.weight_mode, "physical_weight_instances": physical_weights,
                       "physical_w_shape": [physical_weights, args.n, args.k],
                       "serial_gemm_calls_per_batch": batch_count, "native_batched_kernel": False,
                       "weight_bits": 4 if integer or quantized else 16, "activation_bits": 4 if integer else 16,
                       "output_dtype": "int32" if integer else "float16", "output_bytes": batch_count * args.m * args.n * (4 if integer else 2),
                       "activation_storage_bytes": batch_count * args.m * args.k * (1 if integer else 4) // 2,
                       "weight_storage_bytes": physical_weights * args.n * args.k * (1 if integer or quantized else 4) // 2,
                       "scale_storage_bytes": physical_weights * args.n * (args.k // GROUP_SIZE) * 2 if quantized else 0,
                       "cutlass_fp16_tile": names[tile], "correct": True, "validated_matrices": batch_count,
                       "validation_indices": validation_indices, "nominal_ops": nominal_ops(batch_count, args.m, args.k, args.n),
                       "throughput_kind": "integer TOP/s" if integer else "floating nominal TOP/s (= effective TFLOP/s)"}
                payload["results"].append(row)
                timed_graph(lambda op=operator: [op(problem) for problem in problems], timing, guard, row)
                row["total_batch_us"] = row["median_us"]
                row["per_gemm_us"] = amortized_per_gemm_us(row["total_batch_us"], batch_count)
                row["per_gemm_p10_us"] = amortized_per_gemm_us(row["p10_us"], batch_count)
                row["per_gemm_p90_us"] = amortized_per_gemm_us(row["p90_us"], batch_count)
                row["nominal_tops"] = row["nominal_ops"] / (row["total_batch_us"] * 1e6)
                if not integer:
                    row["effective_tflops"] = row["nominal_tops"]
                case_rows[name] = row
                save()
            for row in case_rows.values():
                row["speedup_vs_pytorch"] = case_rows["pytorch_fp16"]["total_batch_us"] / row["total_batch_us"]
                row["speedup_vs_matgptq"] = case_rows["matgptq_w4a16"]["total_batch_us"] / row["total_batch_us"]
            print(f"batch_count={batch_count}, M={args.m},K={args.k},N={args.n}: " + ", ".join(f"{name}={row['total_batch_us']:.3f} us total" for name, row in case_rows.items()), flush=True)
            save()
            del operators, operator, problems, weight_bundle
            gc.collect()
            torch.cuda.empty_cache()


def main():
    args = _parse_args()
    payload = _make_payload(args)
    directory, stem = args.output_dir, args.stem
    def save():
        checkpoint(directory, stem, payload)
    save()
    try:
        guard, linear, backends, telemetry = _initialize_cuda(args, payload)
        save()
        if args.scenario == "dense":
            runner, report = _run_dense, summarize
        elif args.scenario == "int4":
            runner, report = _run_int4, write_table
        else:
            runner, report = _run_serial, write_summary
        runner(args, payload, guard, linear, backends, save)
        guard("after all benchmarks")
        payload["metadata"]["nvidia_smi_after"] = command(*telemetry)
        report(directory, stem, payload)
        payload["metadata"]["status"] = "complete"
    except BaseException as exc:
        payload["metadata"].update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        payload["metadata"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(f"Results saved to {directory / (stem + '.json')}", flush=True)


if __name__ == "__main__":
    main()
