"""Cross-node model qualification and client measurements for a pinned runtime.

The worker extension only reports runtime evidence. It changes no model kernels.
The API is bound to localhost; development RPC is used before timing only.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODEL = "/hf_cache/hub/models--deepseek-ai--DeepSeek-V2-Lite/snapshots/604d5664dddd88a0433dbae533b7fe9472482de0"
TOKENIZER_REPO = "deepseek-ai/DeepSeek-V2-Lite"
MODEL_REVISION = "604d5664dddd88a0433dbae533b7fe9472482de0"
KV_BYTES = 48 * 1024**3
PROMPTS = [
    "The capital of France is",
    "Decode context parallelism shards the KV cache across",
    "Write one sentence about the ocean:",
    "2 + 2 * 3 =",
] + [
    "A red ball is in the box. A blue ball is on the table. " * repeats
    + "The ball in the box is"
    for repeats in (64, 256)
]


class RdmaModelWorkerExtension:
    def rdma_model_evidence(self):
        import torch
        from vllm.distributed.parallel_state import get_dcp_group, get_tp_group
        from vllm.v1.attention.ops.nixl_dcp import _workspaces

        tp, dcp = get_tp_group(), get_dcp_group()
        gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
        return {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "gpu": gpu.name,
            "gpu_uuid": str(gpu.uuid),
            "visible_gpus": torch.cuda.device_count(),
            "tp_rank": tp.rank_in_group,
            "tp_size": tp.world_size,
            "dcp_rank": dcp.rank_in_group,
            "dcp_size": dcp.world_size,
            "nixl_enabled": os.environ.get("VLLM_USE_NIXL_DCP_A2A", "0"),
            "workspaces": [
                {
                    "rank": w.rank,
                    "transports": w.peer_transports,
                    "copy_paths": w.peer_copy_paths,
                    "channels": w.num_channels,
                    "bytes": w.workspace_bytes,
                }
                for w in _workspaces.values()
            ],
        }


def save(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check_prerequisite(directory):
    result = json.loads((directory / "validation.json").read_text())
    if result.get("passed") is not True:
        raise ValueError("Cross-node full-model correctness has not passed")
    for backend in ("nccl", "nixl"):
        info = json.loads((directory / backend / "run_manifest.json").read_text())
        for field, variable in (
            ("image_sha256", "CONTAINER_SHA256"),
            ("source_sha256", "VLLM_SOURCE_SHA256"),
            ("harness_sha256", "RDMA_VALIDATION_HARNESS_SHA256"),
        ):
            if not info.get(field) or info[field] != os.environ[variable]:
                raise ValueError(f"Qualification provenance mismatch: {field}")
        validate_evidence(
            info["workers"],
            backend,
            info.get("gpus_per_node", 1),
            require_copy_paths=info.get("schema_version", 1) >= 2,
        )


def request(url, route, body=None, timeout=180):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url + route,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        content = response.read()
    return json.loads(content) if content else None


def validate_evidence(
    records,
    backend,
    gpus_per_node=1,
    *,
    require_copy_paths=True,
    allow_inactive_nixl_workspace=False,
):
    world = 2 * gpus_per_node
    hosts = [r["host"] for r in records]
    if (
        gpus_per_node not in (1, 2, 8)
        or len(records) != world
        or len(set(hosts)) != 2
        or any(hosts.count(host) != gpus_per_node for host in set(hosts))
    ):
        raise ValueError("Require the requested model workers on two physical hosts")
    if {r["dcp_rank"] for r in records} != set(range(world)):
        raise ValueError("DCP ranks must span the two hosts")
    if len({r["gpu_uuid"] for r in records}) != world:
        raise ValueError("Model workers do not have distinct GPUs")
    hosts_by_rank = {r["dcp_rank"]: r["host"] for r in records}
    for r in records:
        if (r["tp_size"], r["dcp_size"], r["visible_gpus"]) != (
            world,
            world,
            gpus_per_node,
        ):
            raise ValueError(f"Wrong worker placement: {r}")
        if r["tp_rank"] != r["dcp_rank"] or "H100" not in r["gpu"]:
            raise ValueError(f"Wrong worker identity: {r}")
        if r["nixl_enabled"] != ("1" if backend == "nixl" else "0"):
            raise ValueError("Wrong NIXL selector in model worker")
        if backend == "nixl" or allow_inactive_nixl_workspace:
            if not r["workspaces"]:
                raise ValueError("No active NIXL DCP workspace")
            for w in r["workspaces"]:
                transports, paths = [], []
                for peer in range(world):
                    if peer == r["dcp_rank"]:
                        transports.append(["self"])
                        paths.append("self")
                    elif hosts_by_rank[peer] == r["host"]:
                        transports.append(["cuda_ipc"] * w["channels"])
                        paths.append("mapped_p2p")
                    else:
                        transports.append(["rc_mlx5_gda"] * w["channels"])
                        paths.append("nixl_put")
                if w["rank"] != r["dcp_rank"] or w["transports"] != transports:
                    raise ValueError(f"NIXL model workspace has wrong transports: {w}")
                if require_copy_paths and w.get("copy_paths") != paths:
                    raise ValueError(f"NIXL model workspace has wrong copy paths: {w}")
        elif r["workspaces"]:
            raise ValueError("NCCL control unexpectedly has NIXL workspaces")


def manifest(args, evidence):
    return {
        "schema_version": 2,
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "stage": args.action,
        "backend": args.backend,
        "job_id": os.environ["SLURM_JOB_ID"],
        "repetition": int(os.environ.get("RDMA_REPETITION", "0")),
        "hosts": sorted(r["host"] for r in evidence),
        "workers": evidence,
        "image_sha256": os.environ["CONTAINER_SHA256"],
        "source_commit": os.environ["VLLM_SOURCE_COMMIT"],
        "source_sha256": os.environ["VLLM_SOURCE_SHA256"],
        "harness_sha256": os.environ["RDMA_MODEL_HARNESS_SHA256"],
        "trace_sha256": os.environ["TRACE_SHA256"],
        "model": MODEL,
        "tp": 2 * args.gpus_per_node,
        "dcp": 2 * args.gpus_per_node,
        "gpus_per_node": args.gpus_per_node,
        "dtype": "bfloat16",
        "max_model_len": 163840,
        "kv_cache_memory_bytes": KV_BYTES,
        "flashinfer_autotune": False,
        "expert_parallel": True,
        "q_kv_gather": "nccl",
        "custom_all_reduce": False,
        "nixl_channels": 4,
        "nixl_requested_tile_bytes": 65536,
        "concurrency": args.concurrency,
        "request_count": max(128, min(1024, 2 * args.concurrency)),
        "kv_interval_s": 1,
        "kv_max_gap_s": 2.5,
        "scope": f"Two physical nodes; {args.gpus_per_node} H100 per node; one DCP group.",
    }


def qualify(args):
    request(
        args.url,
        "/v1/completions",
        {
            "model": "deepseek-v2-lite",
            "prompt": PROMPTS[:4],
            "temperature": 0,
            "max_tokens": 4,
        },
    )
    request(args.url, "/start_profile", {})
    response = request(
        args.url,
        "/v1/completions",
        {
            "model": "deepseek-v2-lite",
            "prompt": PROMPTS,
            "temperature": 0,
            "max_tokens": 32,
            "ignore_eos": True,
            "logprobs": 5,
            "return_tokens_as_token_ids": True,
            "return_token_ids": True,
        },
        timeout=600,
    )
    save(args.directory / "raw-completions.json", response)
    request(args.url, "/stop_profile", {}, timeout=600)
    choices = sorted(response["choices"], key=lambda c: c["index"])
    if [c["index"] for c in choices] != list(range(6)):
        raise ValueError("Expected six model generations")
    outputs = []
    for prompt, c in zip(PROMPTS, choices):
        if len(c["token_ids"]) != 32 or not c["prompt_token_ids"]:
            raise ValueError("Missing model token IDs or truncated generation")
        steps = []
        for step in c["logprobs"]["top_logprobs"]:
            if any(not token.startswith("token_id:") for token in step):
                raise ValueError("Log probabilities are not indexed by token IDs")
            steps.append({str(int(k.split(":", 1)[1])): v for k, v in step.items()})
        outputs.append(
            {
                "prompt": prompt,
                "prompt_token_ids": c["prompt_token_ids"],
                "token_ids": c["token_ids"],
                "text": c["text"],
                "logprobs": steps,
            }
        )
    save(
        args.directory / "generations.json",
        {
            "tp": 2 * args.gpus_per_node,
            "dcp": 2 * args.gpus_per_node,
            "backend": "a2a",
            "enforce_eager": False,
            "direct_a2a": "0",
            "nixl_a2a": "1" if args.backend == "nixl" else "0",
            "source_commit": os.environ["VLLM_SOURCE_COMMIT"],
            "source_sha256": os.environ["VLLM_SOURCE_SHA256"],
            "model": MODEL,
            "max_model_len": 163840,
            "kv_cache_memory_bytes": KV_BYTES,
            "outputs": outputs,
        },
    )


def worker_kernel_counts(directory, world=2):
    """The serving profiler also emits a CPU-only async API-server trace."""
    from check_nixl_smoke import kernel_counts

    workers, api = [], []
    for record in kernel_counts(directory):
        if ".async_llm." in Path(record["trace"]).name:
            if any(value for key, value in record.items() if key != "trace"):
                raise ValueError("Unexpected DCP kernels in API-server trace")
            api.append(record)
        else:
            workers.append(record)
    expected = [
        f"dp0_pp0_tp{rank}_dcp{rank}_ep{rank}_rank{rank}." for rank in range(world)
    ]
    if len(workers) != world or any(
        sum(Path(record["trace"]).name.startswith(prefix) for record in workers) != 1
        for prefix in expected
    ):
        raise ValueError("Expected one cross-node GPU trace for each DCP rank")
    return workers, api


def check_qualification(directory):
    from check_p2p_smoke import compare
    from check_nixl_smoke import validate_kernel_path

    docs, paths, api_paths = {}, {}, {}
    for backend in ("nccl", "nixl"):
        point = directory / backend
        docs[backend] = json.loads((point / "generations.json").read_text())
        info = json.loads((point / "run_manifest.json").read_text())
        gpus_per_node = info.get("gpus_per_node", 1)
        validate_evidence(
            info["workers"],
            backend,
            gpus_per_node,
            require_copy_paths=info.get("schema_version", 1) >= 2,
        )
        paths[backend], api_paths[backend] = worker_kernel_counts(
            point / "traces", world=2 * gpus_per_node
        )
        for counts in paths[backend]:
            validate_kernel_path(backend, counts)
        for rank in (0, 1):
            log = (point / f"server-rank{rank}.log").read_text()
            if "Using network IB" not in log:
                raise ValueError(
                    f"NCCL IB network not confirmed: {backend} rank {rank}"
                )
    for key in (
        "source_sha256",
        "model",
        "max_model_len",
        "kv_cache_memory_bytes",
        "tp",
        "dcp",
    ):
        if docs["nccl"][key] != docs["nixl"][key]:
            raise ValueError(f"Qualification controls differ: {key}")
    result = {
        "passed": True,
        "numerical": compare(docs["nccl"], docs["nixl"], treatment_backend="nixl"),
        "worker_kernel_counts": paths,
        "api_server_kernel_counts": api_paths,
        "checker_sha256": {
            name: hashlib.sha256(
                (Path(__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in (
                "nixl_rdma_model.py",
                "check_p2p_smoke.py",
                "check_nixl_smoke.py",
            )
        },
        "scope": "Bounded cross-node full-model generation and GPU-RDMA dispatch check.",
    }
    save(directory / "validation.json", result)
    print(json.dumps(result, indent=2), flush=True)


def benchmark(args, info):
    scripts = Path(__file__).resolve().parent
    count = info["request_count"]
    trace = Path("/work/data_prep/dcp_trace_163840.jsonl")
    if hashlib.sha256(trace.read_bytes()).hexdigest() != info["trace_sha256"]:
        raise ValueError("Benchmark trace changed")
    aiperf = "/ctmp/aiperf-venv/bin/aiperf"
    version = subprocess.check_output(
        [
            "/ctmp/aiperf-venv/bin/python",
            "-c",
            "from importlib.metadata import version; print(version('aiperf'))",
        ],
        text=True,
    ).strip()
    if version != "0.12.0":
        raise ValueError(f"Wrong AIperf version: {version}")
    info["aiperf_version"] = version
    info["aiperf_seed"] = 42
    info["aiperf_tokenizer"] = TOKENIZER_REPO
    info["aiperf_tokenizer_revision"] = MODEL_REVISION
    info["qualification_harness_sha256"] = os.environ["RDMA_VALIDATION_HARNESS_SHA256"]
    info["aiperf_requirements_sha256"] = hashlib.sha256(
        (scripts / "aiperf-0.12.0-py312.lock").read_bytes()
    ).hexdigest()
    save(args.directory / "measurement_manifest.json", info)
    subprocess.run(
        ["/ctmp/aiperf-venv/bin/pip", "freeze", "--all"],
        stdout=(args.directory / "aiperf-packages.txt").open("x"),
        check=True,
    )
    samples = args.directory / "kv_usage.jsonl"
    with (args.directory / "kv_usage.log").open("x") as log:
        collector = subprocess.Popen(
            [
                sys.executable,
                str(scripts / "kv_usage.py"),
                "collect",
                "--url",
                args.url + "/metrics",
                "--interval",
                "1",
                "--output",
                str(samples),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                if collector.poll() is not None:
                    raise RuntimeError("KV metric collector exited")
                if samples.exists() and samples.stat().st_size:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("KV metric collector did not start")
            with (args.directory / "aiperf.log").open("x") as output:
                subprocess.run(
                    [
                        aiperf,
                        "profile",
                        "--random-seed",
                        "42",
                        "--model",
                        "deepseek-v2-lite",
                        "--tokenizer",
                        TOKENIZER_REPO,
                        "--tokenizer-revision",
                        MODEL_REVISION,
                        "--url",
                        args.url,
                        "--endpoint-type",
                        "chat",
                        "--custom-dataset-type",
                        "mooncake_trace",
                        "--input-file",
                        str(trace),
                        "--concurrency",
                        str(args.concurrency),
                        "--request-count",
                        str(count),
                        "--streaming",
                        "--extra-inputs",
                        "ignore_eos:true",
                        "--output-artifact-dir",
                        str(args.directory / "aiperf"),
                    ],
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=3 * 3600,
                )
        finally:
            if collector.poll() is None:
                collector.send_signal(signal.SIGTERM)
            collector.wait(timeout=30)
        if collector.returncode:
            raise RuntimeError(f"KV collector failed: {collector.returncode}")
    summary = json.loads(
        (args.directory / "aiperf/profile_export_aiperf.json").read_text()
    )
    if (
        summary["request_count"]["avg"] != count
        or summary.get("error_request_count", {}).get("avg", 0)
        or any(
            not math.isfinite(summary[k]["avg"]) or summary[k]["avg"] <= 0
            for k in ("output_token_throughput", "output_token_throughput_per_user")
        )
    ):
        raise ValueError("Incomplete/failed model performance point")
    subprocess.run(
        [
            sys.executable,
            str(scripts / "kv_usage.py"),
            "summarize",
            "--interval",
            "1",
            "--samples",
            str(samples),
            "--requests",
            str(args.directory / "aiperf/profile_export.jsonl"),
            "--output",
            str(args.directory / "kv_usage.json"),
        ],
        check=True,
    )
    usage = json.loads((args.directory / "kv_usage.json").read_text())
    if len(usage["engines"]) != 1 or any(
        not 0.95 <= u["coverage_fraction"] <= 1 for u in usage["engines"].values()
    ):
        raise ValueError("KV occupancy coverage is insufficient or ambiguous")
    save(args.directory / "completed.json", {"passed": True, "requests": count})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("validate", "benchmark", "check"))
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--backend", choices=("nccl", "nixl"))
    p.add_argument("--concurrency", type=int, default=0)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--server-pid", type=int)
    p.add_argument("--gpus-per-node", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    if args.action == "check":
        check_qualification(args.directory)
        return
    if args.backend is None or args.server_pid is None:
        p.error("backend and server-pid are required")
    if args.action == "benchmark" and args.concurrency not in (32, 128, 512):
        p.error("Expected concurrency 32, 128 or 512")
    if args.action == "benchmark" and args.gpus_per_node != 1:
        p.error("Mixed-topology model performance is not qualified")
    if args.action == "benchmark":
        check_prerequisite(Path(os.environ["RDMA_VALIDATION_CONTAINER_DIR"]))
    for attempt in range(360):
        os.kill(args.server_pid, 0)
        try:
            request(args.url, "/health", timeout=3)
            break
        except (urllib.error.URLError, TimeoutError):
            if attempt == 359:
                raise
            time.sleep(5)
    evidence = request(
        args.url, "/collective_rpc", {"method": "rdma_model_evidence", "timeout": 120}
    )["results"]
    validate_evidence(evidence, args.backend, args.gpus_per_node)
    info = manifest(args, evidence)
    save(args.directory / "run_manifest.json", info)
    if args.action == "validate":
        qualify(args)
    else:
        benchmark(args, info)


if __name__ == "__main__":
    main()
