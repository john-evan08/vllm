"""Full-model qualification, controlled probes and Mooncake projection study."""

import argparse
from copy import copy, deepcopy
import json
import os
from pathlib import Path
import time

import nixl_dsv3 as base
import nixl_mooncake as moon
from check_nixl_smoke import validate_kernel_path
from check_p2p_smoke import compare
from nixl_rdma_model import request, save, validate_evidence, worker_kernel_counts

POLICIES = ("nccl", "before", "after")


def validate_workers(workers, policy):
    validate_evidence(workers, "nccl" if policy == "nccl" else "nixl", 8)
    # Reuse all established serving controls; check new geometry separately.
    controls = deepcopy(workers)
    for row in controls:
        row["workspace_geometry"] = []
    moon.validate_controls(controls)
    for row in workers:
        proof = row["projection"]
        assert proof["policy"] == policy and proof["layers"] == 61
        assert proof["gathered_weight_layers"] == (0 if policy == "after" else 61)
        if policy == "after":
            assert proof["gathered_weight_storage_bytes"] == 0
        else:
            assert proof["weight_shapes"] == [[128, 512, 128]] * 61
        layouts = {"nccl": [], "before": [128], "after": [512], "qualify": [128, 512]}[
            policy
        ]
        assert proof["layer_layouts"] == [layouts] * 61
        assert len(row["workspace_geometry"]) == len(layouts)
        for geometry in row["workspace_geometry"]:
            dim = geometry["head_dim"]
            capacity = 64 if policy == "qualify" and dim == 512 else 16384
            assert [
                geometry[k]
                for k in ("max_tokens", "heads_per_rank", "head_dim", "ubatches")
            ] == [capacity, 8, dim, 1]


def identities(rows):
    return sorted(
        (w["dcp_rank"], w["host"], w["gpu_uuid"], w["kv_capacity"]) for w in rows
    )


def compare_policies(documents):
    """Gate transport equivalence; record the accepted order difference."""
    assert documents["nccl"] == documents["nccl-restored"], "NCCL restoration changed"
    results = {
        "before": compare(
            documents["nccl-before"], documents["before"], treatment_backend="nixl"
        ),
        "after": compare(
            documents["nccl"], documents["after"], treatment_backend="nixl"
        ),
    }
    for reference, treatment in (("nccl-before", "before"), ("nccl", "after")):
        assert documents[reference]["outputs"] == documents[treatment]["outputs"], (
            f"Same-order model outputs differ: {reference}/{treatment}"
        )
    try:
        cross_order = {
            "passed_original_gate": True,
            "comparison": compare(
                documents["nccl"], documents["before"], treatment_backend="nixl"
            ),
        }
    except ValueError as error:
        cross_order = {"passed_original_gate": False, "error": str(error)}
    return {
        "passed": True,
        "comparisons": results,
        "same_order_outputs_and_logprobs_exact": True,
        "nccl_restoration_exact": True,
        "cross_order": cross_order,
        "cross_order_difference_accepted_for_performance": True,
        "authorization": "User explicitly confirmed performance comparison after diagnostic77210 on2026-11-20; this is not task-quality qualification.",
        "scope": "Same initialized model and communicators; exact same-order transport comparisons and unchanged numerical bounds; nine sequential probes and batch16/64 dispatch traces. Timing uses fresh single-policy servers.",
    }


def qualify(args):
    documents = {}
    for index, policy in enumerate(("nccl", "nccl-before", "before", "after", "nccl")):
        label = "nccl-restored" if index == 4 else policy
        moon.reset_cache(args.url)
        switched = request(
            args.url,
            "/collective_rpc",
            {"method": "projection_switch", "args": [policy], "timeout": 600},
            timeout=700,
        )["results"]
        assert switched == [{"policy": policy, "layers": 61}] * 16
        arm = copy(args)
        arm.directory = args.directory / label
        arm.directory.mkdir()
        arm.backend = "nccl" if policy.startswith("nccl") else "nixl"
        before = set((args.directory / "traces").glob("*.pt.trace.json*"))
        moon.qualify(arm, profile_prefix=label)
        trace_dir = arm.directory / "traces"
        trace_dir.mkdir()
        for path in set((args.directory / "traces").glob("*.pt.trace.json*")) - before:
            (trace_dir / path.name.removeprefix(label + "_")).hardlink_to(path)
        paths, api = worker_kernel_counts(trace_dir, world=16)
        for counts in paths:
            validate_kernel_path(arm.backend, counts)
        save(
            arm.directory / "dispatch.json",
            {"workers": paths, "api": api, "passed": True},
        )
        documents[label] = json.loads((arm.directory / "generations.json").read_text())
        assert len(documents[label]["outputs"]) == 9
    save(args.directory / "validation.json", compare_policies(documents))


def controlled(args):
    """Bounded contextual decode probes, not a replacement for Mooncake replay."""

    probe = copy(args)
    probe.data = Path(os.environ["MOONCAKE_QUALIFICATION_DATA"])
    probe.dataset_manifest = json.loads((probe.data / "manifest.json").read_text())
    for length in (8192, 65536):
        data, _ = base.dataset(probe, length)
        # Chat-template tokenization is the same pinned probe construction used
        # in qualification; only the serving format changes to token IDs.
        tokens = request(
            args.url,
            "/tokenize",
            {
                "model": args.config["served_model"],
                "messages": [{"role": "user", "content": data[0]["text"]}],
                "add_generation_prompt": True,
            },
        )["tokens"]
        for batch in (1, 4, 16, 64):
            point = args.directory / f"decode-{length}-b{batch}"
            point.mkdir()
            moon.reset_cache(args.url)
            # One batched API call, same context lengths and one prefix shared
            # across the batch. Report actual DCP rows rather than assuming B.
            body = {
                "model": args.config["served_model"],
                "prompt": [tokens] * batch,
                "temperature": 0,
                "seed": 0,
                "ignore_eos": True,
                "max_tokens": 128,
            }
            request(
                args.url,
                "/collective_rpc",
                {
                    "method": "projection_observe",
                    "kwargs": {"enable": True, "reset": True},
                },
            )
            start = time.monotonic()
            response = request(args.url, "/v1/completions", body, timeout=args.timeout)
            elapsed = time.monotonic() - start
            counts = request(
                args.url,
                "/collective_rpc",
                {"method": "projection_observe", "kwargs": {"enable": False}},
            )["results"]
            assert len(response["choices"]) == batch
            assert response["usage"]["completion_tokens"] == batch * 128
            save(
                point / "result.json",
                {
                    "seconds": elapsed,
                    "usage": response["usage"],
                    "query_histograms": counts,
                    "input_tokens_per_request": len(tokens),
                    "batch": batch,
                    "policy": args.policy,
                    "scope": "Warmup/probe; includes prefill, not isolated decode latency",
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("qualify", "pilot", "benchmark"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--policy", choices=(*POLICIES, "qualify"), required=True)
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--url", required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    config_path = args.config
    args.config = json.loads(config_path.read_text())
    args.backend = "nccl" if args.policy == "nccl" else "nixl"
    args.dataset_manifest = json.loads((args.data / "manifest.json").read_text())
    for name, digest in args.dataset_manifest["files"].items():
        assert base.sha(args.data / name) == digest
    audit_path = Path(os.environ["MOONCAKE_AUDIT"])
    assert base.sha(audit_path) == os.environ["MOONCAKE_AUDIT_SHA256"]
    args.audit = json.loads(audit_path.read_text())
    assert args.audit["passed"]
    assert args.audit["trace_sha256"] == args.dataset_manifest["files"]["trace.jsonl"]
    assert len(args.audit["records"]) == args.dataset_manifest["requests"]
    assert (
        base.sha(Path(os.environ["MOONCAKE_PROBES"]))
        == os.environ["MOONCAKE_PROBES_SHA256"]
    )
    provenance = {
        key: os.environ[var]
        for key, var in (
            ("source_commit", "VLLM_SOURCE_COMMIT"),
            ("source_sha256", "NIXL_OVERLAY_SHA256"),
            ("image_sha256", "CONTAINER_SHA256"),
            ("harness_sha256", "DSV3_HARNESS_SHA256"),
        )
    }
    provenance.update(
        config_sha256=base.sha(config_path),
        data_manifest_sha256=base.sha(args.data / "manifest.json"),
        prompt_audit_sha256=base.sha(audit_path),
        warmup_prompts_sha256=base.sha(Path(os.environ["MOONCAKE_PROBES"])),
    )
    if args.action != "qualify":
        assert args.qualification is not None
        assert json.loads((args.qualification / "validation.json").read_text())[
            "passed"
        ]
        qualified = json.loads((args.qualification / "run_manifest.json").read_text())
        for key in (
            "source_commit",
            "source_sha256",
            "image_sha256",
            "config_sha256",
        ):
            assert qualified[key] == provenance[key], key
        if qualified["harness_sha256"] != provenance["harness_sha256"]:
            assert args.action == "benchmark"
            from qualification_bridge import verify_bridge
            provenance["qualification_bridge"] = verify_bridge(
                Path(__file__).parent, args.qualification, qualified, provenance
            )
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
        args.url, "/collective_rpc", {"method": "projection_evidence"}, timeout=300
    )["results"]
    validate_workers(workers, args.policy)
    if args.action != "qualify":
        assert identities(workers) == identities(qualified["workers"])
    save(
        args.directory / "run_manifest.json",
        {
            **provenance,
            "workers": workers,
            "backend": args.backend,
            "policy": args.policy,
            "stage": args.action,
            "repetition": args.repetition,
            "job_id": os.environ["SLURM_JOB_ID"],
            "startup_seconds": time.monotonic() - start,
        },
    )
    if args.action == "qualify":
        qualify(args)
    else:
        request(args.url, "/collective_rpc", {"method": "projection_observe"})
        if args.action == "pilot":
            controlled(args)
        cases = [16, 64]
        if args.repetition == 2:
            cases.reverse()
        for concurrency in cases:
            # run_cell warms up first; counter reset after warmup excludes it.
            original_warmup = moon.warmup

            def warmup(*a, **kw):
                original_warmup(*a, **kw)
                request(
                    args.url,
                    "/collective_rpc",
                    {
                        "method": "projection_observe",
                        "kwargs": {"enable": True, "reset": True},
                    },
                )

            moon.warmup = warmup
            try:
                moon.run_cell(args, concurrency, pilot=args.action == "pilot")
            finally:
                moon.warmup = original_warmup
            counts = request(
                args.url,
                "/collective_rpc",
                {"method": "projection_observe", "kwargs": {"enable": False}},
            )["results"]
            assert all(sum(r["query_rows"].values()) > 0 for r in counts)
            save(args.directory / f"c{concurrency}" / "query-histograms.json", counts)
    save(args.directory / "pass-complete.json", {"passed": True})


if __name__ == "__main__":
    main()
