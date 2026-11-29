"""Paired DeepSeek-V3 DCP serving with one frozen public Mooncake trace."""

import argparse
from copy import copy
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

import kv_usage
import nixl_dsv3 as base
from nixl_dsv3_switch import run_shared_qualification
from nixl_rdma_model import request, save, validate_evidence

GRAPH_SIZES = [1, 2, 4, 8, 16, 32, 64]
SCOPE = (
    "Nine sequential 32-token generation checks with fixed initialized weights; "
    "standard NCCL, NIXL, exact NCCL restoration; prefix caching enabled and "
    "cleared between arms. Batch16/64 dispatch traces. Correctness retains idle "
    "NIXL registrations in NCCL; timing uses fresh unmodified servers."
)


def validate_controls(workers):
    base.validate_controls(
        workers, prefix_caching=True, max_seqs=64, graph_sizes=GRAPH_SIZES
    )


def drain(url):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        sample = base.metrics(url)
        if all(
            not any(sample["scheduler"][key].values())
            for key in ("num_requests_running", "num_requests_waiting")
        ):
            return sample
        time.sleep(1)
    raise RuntimeError("Outstanding requests after the replay")


def reset_cache(url):
    drain(url)
    result = request(url, "/reset_prefix_cache", {}, timeout=180)
    if result != {"success": True}:
        raise ValueError(f"Prefix-cache reset failed: {result}")
    return {"reset": result, "metrics": drain(url)}


def counters(url):
    with urllib.request.urlopen(url + "/metrics", timeout=30) as response:
        raw = response.read().decode()
    values = {}
    for name in (
        "prefix_cache_queries_total",
        "prefix_cache_hits_total",
        "num_preemptions_total",
    ):
        matches = re.findall(
            r"^vllm:" + name + r"(?:\{[^\n]*\})?\s+(\S+)", raw, re.MULTILINE
        )
        if len(matches) != 1:
            raise ValueError(f"Expected one engine counter: {name}: {matches}")
        values[name] = float(matches[0])
    return {"values": values, "raw": raw, "timestamp_ns": time.time_ns()}


def check_replay(records, expected):
    profiling = [r for r in records if r["metadata"]["benchmark_phase"] == "profiling"]
    if len(profiling) != len(expected):
        raise ValueError("Incomplete trace replay")
    seen = set()
    for row in profiling:
        meta = row["metadata"]
        index = meta["session_num"]
        if index in seen or not 0 <= index < len(expected):
            raise ValueError("Duplicate or unknown trace request")
        seen.add(index)
        wanted = expected[index]
        if (
            row.get("error")
            or meta.get("was_cancelled")
            or meta.get("context_overflow_skip")
        ):
            raise ValueError(f"Failed or skipped request {index}")
        actual = row["metrics"]
        if (
            actual["input_sequence_length"]["value"] != wanted["input_tokens"]
            or actual["output_sequence_length"]["value"] != wanted["output_tokens"]
        ):
            raise ValueError(f"Trace token counts changed at request {index}")
    return profiling


def qualify(args, **kwargs):
    # Retain the established numerical probes and thresholds. The serving
    # controls and batch64 traces are new; timing uses the public trace only.
    probe = copy(args)
    probe.data = Path(os.environ["MOONCAKE_QUALIFICATION_DATA"])
    probe.dataset_manifest = json.loads((probe.data / "manifest.json").read_text())
    probe.config = {**args.config, "input_tokens": [8192, 65536, 122880]}
    base.qualify(probe, profile_sizes=(16, 64), **kwargs)


def warmup(args, concurrency, directory):
    probes = json.loads(Path(os.environ["MOONCAKE_PROBES"]).read_text())
    prompts = probes["warmup"][:concurrency]
    if len(prompts) != concurrency:
        raise ValueError("Insufficient frozen warmup prompts")
    reset_cache(args.url)
    result = request(
        args.url,
        "/v1/completions",
        {
            "model": args.config["served_model"],
            "prompt": [p["text"] for p in prompts],
            "add_special_tokens": False,
            "temperature": 0,
            "seed": 0,
            "ignore_eos": True,
            "max_tokens": 32,
        },
        timeout=args.timeout,
    )
    if (
        len(result["choices"]) != concurrency
        or result["usage"]["completion_tokens"] != 32 * concurrency
        or result["usage"]["prompt_tokens"] != sum(p["input_tokens"] for p in prompts)
    ):
        raise ValueError("Warmup request counts differ")
    save(
        directory / "warmup.json",
        {
            "usage": result["usage"],
            "requests": concurrency,
            "output_tokens_per_request": 32,
        },
    )
    save(directory / "cache-reset-before-measurement.json", reset_cache(args.url))


def run_cell(args, concurrency, *, pilot=False):
    directory = args.directory / f"c{concurrency}"
    directory.mkdir()
    warmup(args, concurrency, directory)
    count = (
        min(128, args.dataset_manifest["requests"])
        if pilot
        else args.dataset_manifest["requests"]
    )
    command = [
        "/ctmp/aiperf-venv/bin/aiperf",
        "profile",
        "--random-seed",
        "42",
        "--model",
        args.config["served_model"],
        "--url",
        args.url,
        "--tokenizer",
        args.config["model_repository"],
        "--tokenizer-revision",
        args.config["model_revision"],
        "--endpoint-type",
        "completions",
        "--custom-dataset-type",
        "mooncake_trace",
        "--dataset-sampling-strategy",
        "sequential",
        "--isl-block-size",
        "512",
        "--input-file",
        str(args.data / "trace.jsonl"),
        "--concurrency",
        str(concurrency),
        "--request-count",
        str(count),
        "--streaming",
        "--use-server-token-count",
        "--extra-inputs",
        "ignore_eos:true",
        "--extra-inputs",
        "temperature:0",
        "--extra-inputs",
        "seed:0",
        "--extra-inputs",
        "add_special_tokens:false",
        "--request-timeout-seconds",
        str(args.timeout),
        "--output-artifact-dir",
        str(directory / "aiperf"),
    ]
    save(
        directory / "measurement_manifest.json",
        {
            "backend": args.backend,
            "repetition": args.repetition,
            "concurrency": concurrency,
            "request_count": count,
            "pilot": pilot,
            "dataset_sha256": args.dataset_manifest["files"]["trace.jsonl"],
            "prompt_audit_sha256": base.sha(Path(os.environ["MOONCAKE_AUDIT"])),
            "pass_manifest_sha256": base.sha(args.directory / "run_manifest.json"),
            "command": command,
            "server_log_begin_offsets": {
                p.name: p.stat().st_size
                for p in args.directory.glob("server-rank*.log")
            },
        },
    )
    before = counters(args.url)
    save(directory / "counters-before.json", before)
    samples = directory / "kv_usage.jsonl"
    with (directory / "kv_usage.log").open("x") as log:
        collector = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("kv_usage.py")),
                "collect",
                "--url",
                args.url + "/metrics",
                "--interval",
                "1",
                "--scheduler",
                "--output",
                str(samples),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30
            while not samples.exists() or not samples.stat().st_size:
                if collector.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Metrics sampler did not start")
                time.sleep(0.1)
            with (directory / "aiperf.log").open("x") as log:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=48 * 3600,
                )
            time.sleep(1.2)
        finally:
            collector.send_signal(signal.SIGTERM)
            collector.wait(timeout=30)
    if collector.returncode:
        raise RuntimeError("Metrics sampler failed")
    save(directory / "drained.json", drain(args.url))
    after = counters(args.url)
    save(directory / "counters-after.json", after)
    summary = json.loads((directory / "aiperf/profile_export_aiperf.json").read_text())
    records = kv_usage.read_jsonl(directory / "aiperf/profile_export.jsonl")
    check_replay(records, args.audit["records"][:count])
    if summary["request_count"]["avg"] != count or summary.get(
        "error_request_count", {}
    ).get("avg", 0):
        raise ValueError("AIperf reported errors or missing requests")
    for name in ("output_token_throughput", "output_token_throughput_per_user"):
        if not math.isfinite(summary[name]["avg"]) or summary[name]["avg"] <= 0:
            raise ValueError(f"Invalid metric: {name}")
    usage = kv_usage.summarize(kv_usage.read_jsonl(samples), records, 1)
    save(directory / "kv_usage.json", usage)
    if len(usage["engines"]) != 1 or any(
        v["coverage_fraction"] < 0.95 for v in usage["engines"].values()
    ):
        raise ValueError("Insufficient KV metric coverage")
    delta = {k: after["values"][k] - before["values"][k] for k in before["values"]}
    if any(v < 0 for v in delta.values()) or delta["prefix_cache_hits_total"] <= 0:
        raise ValueError("Invalid counters or no observed prefix-cache reuse")
    save(
        directory / "completed.json",
        {
            "passed": True,
            "requests": count,
            "pilot": pilot,
            "counter_deltas": delta,
            "server_log_end_offsets": {
                p.name: p.stat().st_size
                for p in args.directory.glob("server-rank*.log")
            },
        },
    )
    print(
        json.dumps(
            {
                "completed": str(directory),
                "requests": count,
                "throughput": summary["output_token_throughput"]["avg"],
                "counters": delta,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("server-args", "qualify-shared", "pilot", "benchmark")
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--backend", choices=("nccl", "nixl"))
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--url")
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    args.config_path = args.config
    args.config = json.loads(args.config.read_text())
    if args.action == "server-args":
        sys.stdout.buffer.write(
            b"\0".join(a.encode() for a in args.config["server_args"]) + b"\0"
        )
        return
    if os.environ.get("DSV3_DIAGNOSTIC_MERGE_FIRST", "0") != "0":
        raise ValueError("Diagnostic kernels are not part of this study")
    args.dataset_manifest = json.loads((args.data / "manifest.json").read_text())
    if (
        args.dataset_manifest["files"]["trace.jsonl"]
        != args.config["workload"]["trace_sha256"]
        or args.dataset_manifest["requests"] != args.config["workload"]["requests"]
        or args.config["source_commit"] != os.environ["VLLM_SOURCE_COMMIT"]
    ):
        raise ValueError("Runtime or dataset differs from the pinned configuration")
    for name, digest in args.dataset_manifest["files"].items():
        if base.sha(args.data / name) != digest:
            raise ValueError(f"Frozen trace file changed: {name}")
    audit_path = Path(os.environ["MOONCAKE_AUDIT"])
    args.audit = json.loads(audit_path.read_text())
    if (
        base.sha(audit_path) != os.environ["MOONCAKE_AUDIT_SHA256"]
        or not args.audit["passed"]
        or args.audit["trace_sha256"] != args.dataset_manifest["files"]["trace.jsonl"]
        or args.audit["tokenizer_revision"] != args.config["model_revision"]
        or len(args.audit["records"]) != args.dataset_manifest["requests"]
    ):
        raise ValueError("Prompt audit does not match the frozen trace")
    if (
        base.sha(Path(os.environ["MOONCAKE_PROBES"]))
        != os.environ["MOONCAKE_PROBES_SHA256"]
    ):
        raise ValueError("Warmup prompts changed")
    provenance = {
        "source_commit": os.environ["VLLM_SOURCE_COMMIT"],
        "source_sha256": os.environ["VLLM_SOURCE_SHA256"],
        "image_sha256": os.environ["CONTAINER_SHA256"],
        "harness_sha256": os.environ["DSV3_HARNESS_SHA256"],
        "config_sha256": base.sha(args.config_path),
        "data_manifest_sha256": base.sha(args.data / "manifest.json"),
        "prompt_audit_sha256": base.sha(audit_path),
        "warmup_prompts_sha256": base.sha(Path(os.environ["MOONCAKE_PROBES"])),
    }
    if args.action in ("pilot", "benchmark"):
        if (
            args.qualification is None
            or not json.loads((args.qualification / "validation.json").read_text())[
                "passed"
            ]
        ):
            raise ValueError("Model qualification has not passed")
        for backend in ("nccl", "nixl"):
            qualified = json.loads(
                (args.qualification / backend / "run_manifest.json").read_text()
            )
            for key in provenance:
                if qualified[key] != provenance[key]:
                    raise ValueError(f"Qualification generation differs: {key}")
    start = time.monotonic()
    while time.monotonic() - start < 7200:
        os.kill(args.server_pid, 0)
        try:
            request(args.url, "/health", timeout=5)
            break
        except Exception:
            time.sleep(5)
    else:
        raise TimeoutError("Model startup exceeded two hours")
    workers = request(
        args.url, "/collective_rpc", {"method": "dsv3_evidence"}, timeout=300
    )["results"]
    validate_evidence(workers, args.backend, 8)
    validate_controls(workers)
    if args.action in ("pilot", "benchmark"):
        def identities(rows):
            return sorted(
                (w["dcp_rank"], w["host"], w["gpu_uuid"], w["kv_capacity"])
                for w in rows
            )
        if identities(workers) != identities(qualified["workers"]):
            raise ValueError(
                "Timing and qualification must use the same GPUs and KV capacity"
            )
    if args.action in ("pilot", "benchmark") and any(
        "diagnostic" in w or "qualification" in w for w in workers
    ):
        raise ValueError("Timing requires independent production initialization")
    if args.action == "benchmark" and any(
        w["observability"]
        != {
            "watchdog_enabled": True,
            "watchdog_timeout_seconds": 30,
            "watchdog_poll_seconds": 5,
        }
        for w in workers
    ):
        raise ValueError("Timing requires the common watchdog")
    manifest = {
        **provenance,
        "schema_version": 1,
        "stage": args.action,
        "backend": args.backend,
        "repetition": args.repetition,
        "job_id": os.environ["SLURM_JOB_ID"],
        "workers": workers,
        "gpus_per_node": 8,
        "startup_seconds": time.monotonic() - start,
    }
    save(args.directory / "run_manifest.json", manifest)
    if args.action == "qualify-shared":
        if args.backend != "nixl" or os.environ["DSV3_STAGE"] != "qualify-shared":
            raise ValueError("Qualification needs its dedicated NIXL-initialized stage")
        run_shared_qualification(
            args,
            manifest,
            control_validator=validate_controls,
            qualifier=qualify,
            drain_fn=reset_cache,
            scope=SCOPE,
        )
    elif args.action == "pilot":
        run_cell(args, max(args.config["concurrencies"]), pilot=True)
    else:
        cases = args.config["concurrencies"]
        if args.repetition == 2:
            cases = list(reversed(cases))
        for concurrency in cases:
            run_cell(args, concurrency)
    save(args.directory / "pass-complete.json", {"passed": True})


if __name__ == "__main__":
    main()
