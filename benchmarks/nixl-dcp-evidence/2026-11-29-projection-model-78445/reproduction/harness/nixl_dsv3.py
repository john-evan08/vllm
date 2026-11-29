"""Pinned DeepSeek-V3 study client; reuse the established RDMA/numerical gates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

import kv_usage
from nixl_rdma_model import (
    PROMPTS,
    RdmaModelWorkerExtension,
    check_qualification,
    request,
    save,
    validate_evidence,
)


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def kv_group_evidence(group):
    """Read both historical shared-spec and current per-layer KV groups."""
    if hasattr(group, "kv_cache_specs"):
        specs = list(group.kv_cache_specs.values())
        block_size = group.block_size
    else:
        specs = [group.kv_cache_spec]
        block_size = group.kv_cache_spec.block_size
    if not specs or any(spec.block_size != block_size for spec in specs):
        raise ValueError("Missing or inconsistent KV group specifications")
    names = sorted({type(spec).__name__ for spec in specs})
    return {
        "layers": len(group.layer_names),
        "block_size": block_size,
        "spec": names[0] if len(names) == 1 else names,
    }


class Dsv3WorkerExtension(RdmaModelWorkerExtension):
    def dsv3_evidence(self):
        import torch
        from vllm.v1.attention.ops.nixl_dcp import _workspaces

        result = self.rdma_model_evidence()
        cfg = self.vllm_config
        kv = self.model_runner.kv_cache_config
        result["observability"] = {
            "watchdog_enabled": bool(cfg.watchdog_config.dump_dir),
            "watchdog_timeout_seconds": cfg.watchdog_config.timeout,
            "watchdog_poll_seconds": cfg.watchdog_config.check_interval,
        }
        result["controls"] = {
            "dtype": str(self.model_config.dtype),
            "quantization": self.model_config.quantization,
            "max_model_len": self.model_config.max_model_len,
            "kv_dtype": self.cache_config.cache_dtype,
            "kv_budget": self.cache_config.kv_cache_memory_bytes,
            "prefix_caching": self.cache_config.enable_prefix_caching,
            "max_batched_tokens": self.scheduler_config.max_num_batched_tokens,
            "max_seqs": self.scheduler_config.max_num_seqs,
            "attention_backend": str(cfg.attention_config.backend),
            "moe_backend": cfg.kernel_config.moe_backend,
            "graph_mode": str(cfg.compilation_config.cudagraph_mode),
            "graph_sizes": cfg.compilation_config.cudagraph_capture_sizes,
            "dp": self.parallel_config.data_parallel_size,
            "pp": self.parallel_config.pipeline_parallel_size,
            "pcp": self.parallel_config.prefill_context_parallel_size,
            "ep": self.parallel_config.enable_expert_parallel,
            "use_all2all": self.parallel_config.use_all2all,
            "q_replicate": self.parallel_config.dcp_q_replicate,
        }
        result["kv_capacity"] = {
            "num_blocks": kv.num_blocks,
            "allocated_bytes": sum(t.size for t in kv.kv_cache_tensors),
            "groups": [kv_group_evidence(g) for g in kv.kv_cache_groups],
        }
        result["gpu_memory"] = {
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "free_total": list(torch.cuda.mem_get_info()),
        }
        result["workspace_geometry"] = [
            {
                "max_tokens": w.max_num_tokens,
                "heads_per_rank": w.heads_per_rank,
                "head_dim": w.head_dim,
                "ubatches": w.num_ubatches,
                "tile_tokens": w.tile_tokens,
                "tile_stride": w.tile_stride,
                "peer_bytes": w.peer_bytes,
            }
            for w in _workspaces.values()
        ]
        return result


def validate_controls(workers, *, prefix_caching=False, max_seqs=32, graph_sizes=None):
    expected = {
        "dtype": "torch.bfloat16",
        "quantization": "fp8",
        "max_model_len": 131072,
        "kv_dtype": "bfloat16",
        "kv_budget": 17179869184,
        "prefix_caching": prefix_caching,
        "max_batched_tokens": 16384,
        "max_seqs": max_seqs,
        "moe_backend": "deep_gemm",
        "dp": 1,
        "pp": 1,
        "pcp": 1,
        "ep": True,
        "use_all2all": False,
        "q_replicate": False,
    }
    for worker in workers:
        actual = worker["controls"]
        if any(actual.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Unexpected resolved model configuration: {actual}")
        if (
            not actual["attention_backend"].endswith("FLASHMLA")
            or "PIECEWISE" not in actual["graph_mode"]
        ):
            raise ValueError(f"Wrong attention/graph backend: {actual}")
        if sorted(actual["graph_sizes"]) != (graph_sizes or [1, 2, 4, 8, 16, 32]):
            raise ValueError("Unexpected graph capture sizes")
        if worker["kv_capacity"]["allocated_bytes"] > 17179869184:
            raise ValueError("Allocated KV exceeds the common budget")
        for geometry in worker["workspace_geometry"]:
            if [
                geometry[k]
                for k in ("max_tokens", "heads_per_rank", "head_dim", "ubatches")
            ] != [16384, 8, 512, 1]:
                raise ValueError(f"Unexpected NIXL model workspace: {geometry}")
    if any(w["kv_capacity"] != workers[0]["kv_capacity"] for w in workers):
        raise ValueError("Unequal KV capacity across model workers")


def metrics(url):
    with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
        text = response.read().decode()
    return {
        "values": kv_usage.parse_metrics(text),
        "scheduler": kv_usage.parse_scheduler(text),
    }


def drain(url):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        sample = metrics(url)
        if not any(sample["values"].values()) and all(
            not any(sample["scheduler"][k].values())
            for k in ("num_requests_running", "num_requests_waiting")
        ):
            return sample
        time.sleep(1)
    raise ValueError("Server did not drain live requests and KV")


def dataset(args, length):
    path = args.data / f"input-{length}.jsonl"
    info = next(
        d for d in args.dataset_manifest["datasets"] if d["input_tokens"] == length
    )
    if sha(path) != info["sha256"]:
        raise ValueError("Frozen dataset changed")
    return [json.loads(line) for line in path.open()], info


def preflight_tokens(args):
    results = []
    for length in args.config["input_tokens"]:
        data, info = dataset(args, length)
        result = request(
            args.url,
            "/tokenize",
            {
                "model": args.config["served_model"],
                "messages": [{"role": "user", "content": data[0]["text"]}],
                "add_generation_prompt": True,
            },
            timeout=300,
        )
        ids_hash = hashlib.sha256(
            json.dumps(result["tokens"], separators=(",", ":")).encode()
        ).hexdigest()
        if (
            result["count"] != length
            or ids_hash != info["records"][0]["rendered_ids_sha256"]
        ):
            raise ValueError(f"Server tokenizer differs from frozen dataset: {length}")
        results.append({"input_tokens": length, "rendered_ids_sha256": ids_hash})
    save(args.directory / "tokenizer-preflight.json", results)


def warmup(args, length, concurrency, directory, output_tokens=32):
    records, _ = dataset(args, length)

    def one(row):
        start = time.time_ns()
        result = request(
            args.url,
            "/v1/chat/completions",
            {
                "model": args.config["served_model"],
                "messages": [{"role": "user", "content": row["text"]}],
                "temperature": 0,
                "seed": 0,
                "ignore_eos": True,
                "max_tokens": output_tokens,
            },
            timeout=args.timeout,
        )
        if (
            result["usage"]["prompt_tokens"] != length
            or result["usage"]["completion_tokens"] != output_tokens
        ):
            raise ValueError("Warmup/pilot token counts differ from the manifest")
        return {"start_ns": start, "end_ns": time.time_ns(), "usage": result["usage"]}

    drain(args.url)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, records[:concurrency]))
    save(directory / "warmup.json", results)
    save(directory / "drained-after-warmup.json", drain(args.url))


def qualify(args, *, profile=True, profile_prefix=None, profile_sizes=(4, 16, 32)):
    # Profile a bounded short call after warmup; long-context numerical probes
    # remain outside profiling so trace volume cannot distort those requests.
    body = {
        "model": args.config["served_model"],
        "prompt": PROMPTS[:4],
        "temperature": 0,
        "seed": 0,
        "max_tokens": 8,
        "ignore_eos": True,
    }
    for size in profile_sizes:
        request(
            args.url,
            "/v1/completions",
            {**body, "prompt": [PROMPTS[i % 4] for i in range(size)]},
            timeout=args.timeout,
        )
    if profile:
        request(
            args.url, "/start_profile", {"profile_prefix": profile_prefix}, timeout=300
        )
        for size in profile_sizes:
            request(
                args.url,
                "/v1/completions",
                {**body, "prompt": [PROMPTS[i % 4] for i in range(size)]},
                timeout=args.timeout,
            )
        request(args.url, "/stop_profile", {}, timeout=600)
    prompts = list(PROMPTS)
    for length in args.config["input_tokens"]:
        data, _ = dataset(args, length)
        tokenized = request(
            args.url,
            "/tokenize",
            {
                "model": args.config["served_model"],
                "messages": [{"role": "user", "content": data[0]["text"]}],
                "add_generation_prompt": True,
            },
            timeout=300,
        )
        prompts.append(tokenized["tokens"])
    outputs = []
    for i, prompt in enumerate(prompts):
        result = request(
            args.url,
            "/v1/completions",
            {
                **body,
                "prompt": prompt,
                "max_tokens": 32,
                "logprobs": 5,
                "return_tokens_as_token_ids": True,
                "return_token_ids": True,
            },
            timeout=args.timeout,
        )
        save(args.directory / f"raw-generation-{i}.json", result)
        choice = result["choices"][0]
        if (
            len(result["choices"]) != 1
            or len(choice["token_ids"]) != 32
            or not choice["prompt_token_ids"]
        ):
            raise ValueError("Missing or truncated model generation")
        steps = []
        for step in choice["logprobs"]["top_logprobs"]:
            if any(not k.startswith("token_id:") for k in step):
                raise ValueError("Missing token-indexed top-five logprobs")
            steps.append({str(int(k.split(":", 1)[1])): v for k, v in step.items()})
        outputs.append(
            {
                "prompt_token_ids": choice["prompt_token_ids"],
                "token_ids": choice["token_ids"],
                "text": choice["text"],
                "logprobs": steps,
            }
        )
    save(
        args.directory / "generations.json",
        {
            "tp": 16,
            "dcp": 16,
            "backend": "a2a",
            "enforce_eager": False,
            "direct_a2a": "0",
            "nixl_a2a": str(int(args.backend == "nixl")),
            "source_commit": os.environ["VLLM_SOURCE_COMMIT"],
            "source_sha256": os.environ["VLLM_SOURCE_SHA256"],
            "model": args.config["model_repository"]
            + "@"
            + args.config["model_revision"],
            "max_model_len": 131072,
            "kv_cache_memory_bytes": 17179869184,
            "outputs": outputs,
        },
    )


def benchmark_cell(args, length, concurrency):
    directory = args.directory / f"input{length}-c{concurrency}"
    directory.mkdir()
    records, data_info = dataset(args, length)
    warmup(args, length, concurrency, directory)
    count = max(16, 4 * concurrency)
    # A bounded file plus explicit sequential sampling fixes the same request
    # subset in each arm, independent of response-dependent dispatch timing.
    selected = directory / "requests.jsonl"
    with selected.open("x") as target:
        for row in records[:count]:
            target.write(json.dumps(row) + "\n")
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
        "chat",
        "--custom-dataset-type",
        "single_turn",
        "--dataset-sampling-strategy",
        "sequential",
        "--input-file",
        str(selected),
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
        "--request-timeout-seconds",
        str(args.timeout),
        "--output-artifact-dir",
        str(directory / "aiperf"),
    ]
    log_offsets = {
        p.name: p.stat().st_size for p in args.directory.glob("server-rank*.log")
    }
    save(
        directory / "measurement_manifest.json",
        {
            "backend": args.backend,
            "repetition": args.repetition,
            "input_tokens": length,
            "output_tokens": 512,
            "concurrency": concurrency,
            "request_count": count,
            "dataset_sha256": data_info["sha256"],
            "selected_requests_sha256": sha(selected),
            "command": command,
            "pass_manifest_sha256": sha(args.directory / "run_manifest.json"),
            "server_log_begin_offsets": log_offsets,
        },
    )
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
                    timeout=args.timeout * 5,
                )
            # Retain a sample beyond the request window for interpolation.
            time.sleep(1.2)
        finally:
            collector.send_signal(signal.SIGTERM)
            collector.wait(timeout=30)
    if collector.returncode:
        raise RuntimeError("Metrics sampler failed")
    summary = json.loads((directory / "aiperf/profile_export_aiperf.json").read_text())
    requests = kv_usage.read_jsonl(directory / "aiperf/profile_export.jsonl")
    profiling = [r for r in requests if r["metadata"]["benchmark_phase"] == "profiling"]
    if (
        len(profiling) != count
        or summary["request_count"]["avg"] != count
        or summary.get("error_request_count", {}).get("avg", 0)
    ):
        raise ValueError("Incomplete measurement")
    for row in profiling:
        if (
            row.get("error")
            or row["metrics"]["input_sequence_length"]["value"] != length
            or row["metrics"]["output_sequence_length"]["value"] != 512
        ):
            raise ValueError("Server-reported request token counts do not match")
    for name in ("output_token_throughput", "output_token_throughput_per_user"):
        if not math.isfinite(summary[name]["avg"]) or summary[name]["avg"] <= 0:
            raise ValueError("Invalid measurement metric")
    usage = kv_usage.summarize(kv_usage.read_jsonl(samples), requests, 1)
    save(directory / "kv_usage.json", usage)
    if len(usage["engines"]) != 1 or any(
        v["coverage_fraction"] < 0.95 for v in usage["engines"].values()
    ):
        raise ValueError("Insufficient KV sampling coverage")
    save(directory / "drained-after-measurement.json", drain(args.url))
    save(
        directory / "completed.json",
        {
            "passed": True,
            "requests": count,
            "server_log_end_offsets": {
                p.name: p.stat().st_size
                for p in args.directory.glob("server-rank*.log")
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "validate",
            "pilot",
            "benchmark",
            "check",
            "server-args",
            "switch-diagnostic",
            "qualify-shared",
            "stall-diagnostic",
        ),
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--backend", choices=("nccl", "nixl"))
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--url")
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    if args.action in ("benchmark", "pilot") and (
        os.environ.get("DSV3_STAGE") in ("diagnostic", "switch", "stall")
        or os.environ.get("DSV3_DIAGNOSTIC_MERGE_FIRST") == "1"
    ):
        raise ValueError("Diagnostic projection overrides cannot be timed")
    args.config_path, args.config = args.config, json.loads(args.config.read_text())
    if args.action == "server-args":
        sys.stdout.buffer.write(
            b"\0".join(a.encode() for a in args.config["server_args"]) + b"\0"
        )
        return
    if args.action == "check":
        first = json.loads((args.directory / "nccl/run_manifest.json").read_text())
        if "qualification_method" in first:
            from nixl_dsv3_switch import check_shared_qualification

            check_shared_qualification(args.directory)
            return
        documents = [
            json.loads((args.directory / b / "run_manifest.json").read_text())
            for b in ("nccl", "nixl")
        ]
        for doc in documents:
            if any("diagnostic" in worker for worker in doc["workers"]):
                raise ValueError("Diagnostic overrides cannot qualify performance")
            validate_controls(doc["workers"])
        for key in (
            "image_sha256",
            "source_commit",
            "source_sha256",
            "config_sha256",
            "data_manifest_sha256",
            "harness_sha256",
        ):
            if not documents[0][key] or documents[0][key] != documents[1][key]:
                raise ValueError(f"Qualification provenance differs: {key}")
        if (
            documents[0]["workers"][0]["kv_capacity"]
            != documents[1]["workers"][0]["kv_capacity"]
        ):
            raise ValueError("KV capacity differs between arms")
        check_qualification(args.directory)
        return
    args.dataset_manifest = json.loads((args.data / "manifest.json").read_text())
    if args.dataset_manifest["config_sha256"] != sha(args.config_path):
        raise ValueError("Dataset was generated for a different configuration")
    if args.action in ("pilot", "benchmark"):
        if (
            args.qualification is None
            or not json.loads((args.qualification / "validation.json").read_text())[
                "passed"
            ]
        ):
            raise ValueError("Full-model correctness must pass before pilot/timing")
        for backend in ("nccl", "nixl"):
            qualified = json.loads(
                (args.qualification / backend / "run_manifest.json").read_text()
            )
            if any("diagnostic" in worker for worker in qualified["workers"]):
                raise ValueError("Diagnostic overrides cannot qualify performance")
            for key, value in {
                "image_sha256": os.environ["CONTAINER_SHA256"],
                "source_commit": os.environ["VLLM_SOURCE_COMMIT"],
                "source_sha256": os.environ["VLLM_SOURCE_SHA256"],
                "config_sha256": sha(args.config_path),
                "data_manifest_sha256": sha(args.data / "manifest.json"),
            }.items():
                if qualified[key] != value:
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
    evidence = request(
        args.url, "/collective_rpc", {"method": "dsv3_evidence"}, timeout=300
    )
    evidence = evidence["results"]
    validate_evidence(evidence, args.backend, 8)
    validate_controls(evidence)
    if args.action == "benchmark" and any(
        w["observability"]
        != {
            "watchdog_enabled": True,
            "watchdog_timeout_seconds": 30,
            "watchdog_poll_seconds": 5,
        }
        for w in evidence
    ):
        raise ValueError("All timing workers must use the same stack-dump watchdog")
    save(
        args.directory / "run_manifest.json",
        {
            "schema_version": 3,
            "stage": args.action,
            "backend": args.backend,
            "repetition": args.repetition,
            "gpus_per_node": 8,
            "workers": evidence,
            "job_id": os.environ["SLURM_JOB_ID"],
            "source_commit": os.environ["VLLM_SOURCE_COMMIT"],
            "source_sha256": os.environ["VLLM_SOURCE_SHA256"],
            "image_sha256": os.environ["CONTAINER_SHA256"],
            "harness_sha256": os.environ["DSV3_HARNESS_SHA256"],
            "config_sha256": sha(args.config_path),
            "data_manifest_sha256": sha(args.data / "manifest.json"),
            "startup_seconds": time.monotonic() - start,
        },
    )
    preflight_tokens(args)
    if args.action == "qualify-shared":
        from nixl_dsv3_switch import run_shared_qualification

        if os.environ.get("DSV3_STAGE") != "qualify-shared" or args.backend != "nixl":
            raise ValueError(
                "Shared qualification requires its own NIXL-initialized stage"
            )
        run_shared_qualification(
            args, json.loads((args.directory / "run_manifest.json").read_text())
        )
    elif args.action == "switch-diagnostic":
        from nixl_dsv3_switch import run_switch_diagnostic

        if os.environ.get("DSV3_STAGE") != "switch" or args.backend != "nixl":
            raise ValueError("Switch diagnosis requires its own NIXL-initialized stage")
        run_switch_diagnostic(
            args, json.loads((args.directory / "run_manifest.json").read_text())
        )
    elif args.action == "validate":
        qualify(args)
        if os.environ.get("DSV3_STAGE") == "diagnostic":
            from copy import copy

            repeated = copy(args)
            repeated.directory = args.directory / "repeat2"
            repeated.directory.mkdir()
            qualify(repeated, profile=False)
    elif args.action == "stall-diagnostic":
        if os.environ.get("DSV3_STAGE") != "stall" or args.backend != "nccl":
            raise ValueError("Stall reproduction requires its own NCCL stage")
        cases = (
            list(
                itertools.product(
                    args.config["input_tokens"], args.config["concurrencies"]
                )
            )
            + [(122880, 16), (122880, 32)] * 2
        )
        save(
            args.directory / "diagnostic-design.json",
            {
                "scope": "Untimed reproduction of the mixed prefill/decode stall",
                "performance_eligible": False,
                "output_tokens": 32,
                "cases": cases,
            },
        )
        for index, (length, concurrency) in enumerate(cases):
            directory = args.directory / f"wave{index:02d}-input{length}-c{concurrency}"
            directory.mkdir()
            warmup(args, length, concurrency, directory, output_tokens=32)
    elif args.action == "pilot":
        long_waves = int(os.environ.get("DSV3_PILOT_LONG_WAVES", "1"))
        if not 1 <= long_waves <= 8:
            raise ValueError("Pilot long-wave count must be between one and eight")
        save(
            args.directory / "pilot-design.json",
            {
                "scope": "Untimed sizing and sustained model-load health preflight",
                "long_waves": long_waves,
                "long_input_tokens": [65536, 122880],
                "output_tokens": 512,
                "performance_eligible": False,
            },
        )
        cases = [(8192, 1, 1)] + [
            (length, 32, n)
            for length in (65536, 122880)
            for n in range(1, long_waves + 1)
        ]
        for length, concurrency, wave in cases:
            suffix = f"-wave{wave}" if wave > 1 else ""
            directory = args.directory / f"input{length}-c{concurrency}{suffix}"
            directory.mkdir()
            warmup(args, length, concurrency, directory, output_tokens=512)
    else:
        points = list(
            itertools.product(args.config["input_tokens"], args.config["concurrencies"])
        )
        if args.repetition == 2:
            points.reverse()
        for length, concurrency in points:
            benchmark_cell(args, length, concurrency)
    save(args.directory / "pass-complete.json", {"passed": True})


if __name__ == "__main__":
    main()
