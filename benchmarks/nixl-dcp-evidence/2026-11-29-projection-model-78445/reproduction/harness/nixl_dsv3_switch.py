"""DCP diagnosis and paired correctness with one model and fixed communicators.

Timing always uses independent, unmodified servers. Shared qualification binds
only the production NCCL/NIXL functions; the chunked reference is diagnostic.
"""

from copy import copy, deepcopy
import functools
import json
import os
from pathlib import Path

from nixl_dsv3 import Dsv3WorkerExtension, drain, qualify, sha, validate_controls
from nixl_rdma_model import request, save, validate_evidence, worker_kernel_counts

SHARED_METHOD = "single-instance-standard-nccl-nixl-nccl"


def _binding(function):
    if function is None:
        return None
    while isinstance(function, functools.partial):
        function = function.func
    return function.__module__ + "." + function.__qualname__


def _chunked_nccl(partial, lse, *, cp_group, is_lse_base_on_e, **mask):
    """Same per-row NCCL merge, bounded temporary storage alongside NIXL.

    This reference is diagnostic only. Small calls use the unchanged upstream
    function; large calls split independent token rows to avoid holding another
    four-GiB send/receive allocation alongside the registered NIXL workspace.
    """
    import torch
    from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

    if partial.shape[0] <= 2048:
        return dcp_a2a_lse_reduce(
            partial,
            lse,
            cp_group=cp_group,
            is_lse_base_on_e=is_lse_base_on_e,
            **mask,
        )
    result = torch.empty(
        (partial.shape[0], partial.shape[1] // cp_group.world_size, partial.shape[2]),
        device=partial.device,
        dtype=partial.dtype,
    )
    for start in range(0, partial.shape[0], 2048):
        stop = min(start + 2048, partial.shape[0])
        local_mask = dict(mask)
        starts = local_mask.get("query_start_loc")
        if starts is not None:
            local_mask["query_start_loc"] = (starts - start).clamp(0, stop - start)
        dcp_a2a_lse_reduce(
            partial[start:stop],
            lse[start:stop],
            cp_group=cp_group,
            is_lse_base_on_e=is_lse_base_on_e,
            out=result[start:stop],
            **local_mask,
        )
    return result


class SwitchWorkerExtension(Dsv3WorkerExtension):
    def dsv3_evidence(self):
        result = super().dsv3_evidence()
        key = (
            "qualification"
            if os.environ.get("DSV3_STAGE") == "qualify-shared"
            else "diagnostic"
        )
        result[key] = {"timing_eligible": False, "mode": "initialization"}
        return result

    def dsv3_validate_chunked_reference(self):
        import torch
        from vllm.v1.attention.ops.nixl_dcp import _workspaces

        if os.environ.get("DSV3_STAGE") != "switch" or len(_workspaces) != 1:
            raise RuntimeError("Unexpected chunked-reference diagnostic setup")
        workspace = next(iter(_workspaces.values()))
        generator = torch.Generator(device=workspace.device).manual_seed(
            912 + workspace.rank
        )
        partial = torch.randn(
            (4096, 128, 512),
            device=workspace.device,
            dtype=workspace.dtype,
            generator=generator,
        )
        lse = torch.randn((128, 4096), device=workspace.device, generator=generator).T
        lengths = [0 if workspace.rank % divisor == 0 else 128 for divisor in (3, 4, 7)]
        starts = [0, 1024, 3072, 4096]
        for index, length in enumerate(lengths):
            if length == 0:
                partial[starts[index] : starts[index + 1]].fill_(float("nan"))
        mask = {
            "seq_lens": torch.tensor(
                lengths, device=workspace.device, dtype=torch.int32
            ),
            "query_start_loc": torch.tensor(
                starts, device=workspace.device, dtype=torch.int32
            ),
        }
        actual = workspace.lse_reduce(partial, lse, is_lse_base_on_e=True, **mask)
        expected = _chunked_nccl(
            partial,
            lse,
            cp_group=workspace.group,
            is_lse_base_on_e=True,
            **mask,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return {
            "rank": workspace.rank,
            "tokens": 4096,
            "chunk_tokens": 2048,
            "strided_lse": True,
            "empty_shards": True,
            "passed": True,
        }

    def dsv3_switch(self, mode):
        import torch
        from vllm.model_executor.utils import replace_parameter
        from vllm.v1.attention.ops.dcp import (
            dcp_a2a_lse_reduce,
            dcp_a2a_v_up_proj_lse_reduce,
        )

        shared = os.environ.get("DSV3_STAGE") == "qualify-shared"
        if os.environ.get("DSV3_STAGE") not in ("switch", "qualify-shared"):
            raise RuntimeError("Backend switching is restricted to correctness")
        if mode not in ("nixl", "nccl-merge-first", "nccl-standard"):
            raise ValueError(mode)
        if shared and mode == "nccl-merge-first":
            raise ValueError("Shared qualification requires production NCCL functions")
        torch.cuda.synchronize()
        if not hasattr(self, "_dsv3_switch_layers"):
            layers = [
                m
                for m in self.model_runner.model.modules()
                if getattr(m, "dcp_manager", None) is not None
            ]
            if len(layers) != 61:
                raise RuntimeError("Expected all 61 MLA layers")
            self._dsv3_switch_layers = []
            for layer in layers:
                manager = layer.dcp_manager
                if layer.W_UV_dcp is not None or manager.v_up_proj_combine is not None:
                    raise RuntimeError(
                        "Switch diagnosis must start from unchanged NIXL"
                    )
                self._dsv3_switch_layers.append(
                    {
                        "layer": layer,
                        "nixl": manager.combine,
                        "base_e": manager.combine.keywords["is_lse_base_on_e"],
                        "projected_weights": None,
                    }
                )
        for entry in self._dsv3_switch_layers:
            layer = entry["layer"]
            manager = layer.dcp_manager
            manager.v_up_proj_combine = None
            layer.W_UV_dcp = None
            if mode == "nixl":
                manager.combine = entry["nixl"]
            else:
                manager.combine = functools.partial(
                    dcp_a2a_lse_reduce if shared else _chunked_nccl,
                    cp_group=manager.group,
                    is_lse_base_on_e=entry["base_e"],
                )
            if mode == "nccl-standard":
                if entry["projected_weights"] is None:
                    gathered = manager.group.all_gather(layer.W_UV.contiguous(), dim=0)
                    replace_parameter(layer, "W_UV_dcp", gathered)
                    entry["projected_weights"] = layer.W_UV_dcp
                else:
                    layer.W_UV_dcp = entry["projected_weights"]
                manager.v_up_proj_combine = functools.partial(
                    dcp_a2a_v_up_proj_lse_reduce,
                    cp_group=manager.group,
                    is_lse_base_on_e=entry["base_e"],
                )
        os.environ["VLLM_USE_NIXL_DCP_A2A"] = "1" if mode == "nixl" else "0"
        torch.cuda.synchronize()
        evidence = self.dsv3_evidence()
        evidence["qualification" if shared else "diagnostic"] = {
            "mode": mode,
            "method": SHARED_METHOD if shared else "diagnostic",
            "layers": len(self._dsv3_switch_layers),
            "projection_first_capable_layers": sum(
                e["layer"].dcp_manager.v_up_proj_combine is not None
                for e in self._dsv3_switch_layers
            ),
            "bindings": [
                {
                    "combine": _binding(e["layer"].dcp_manager.combine),
                    "projection": _binding(e["layer"].dcp_manager.v_up_proj_combine),
                }
                for e in self._dsv3_switch_layers
            ],
            "nccl_merge_first_chunk_tokens": None if shared else 2048,
            "timing_eligible": False,
        }
        if not shared:
            evidence["diagnostic"]["performance_eligible"] = False
        return evidence


def validate_shared_workers(workers, backend, *, control_validator=None):
    """Registered NIXL buffers may remain idle in the NCCL correctness arm."""
    validate_evidence(
        workers, backend, 8, allow_inactive_nixl_workspace=backend == "nccl"
    )
    (control_validator or validate_controls)(workers)
    dcp = "vllm.v1.attention.ops.dcp."
    expected = {
        "combine": "vllm.v1.attention.ops.nixl_dcp.NixlDCPA2AWorkspace.lse_reduce"
        if backend == "nixl"
        else dcp + "dcp_a2a_lse_reduce",
        "projection": None
        if backend == "nixl"
        else dcp + "dcp_a2a_v_up_proj_lse_reduce",
    }
    for worker in workers:
        proof = worker.get("qualification", {})
        if (
            "diagnostic" in worker
            or proof.get("method") != SHARED_METHOD
            or proof.get("mode") != ("nixl" if backend == "nixl" else "nccl-standard")
            or proof.get("layers") != 61
            or proof.get("projection_first_capable_layers")
            != (0 if backend == "nixl" else 61)
            or proof.get("bindings") != [expected] * 61
            or proof.get("nccl_merge_first_chunk_tokens") is not None
            or proof.get("timing_eligible") is not False
        ):
            raise ValueError(
                "Shared qualification requires every production layer binding"
            )


def check_shared_qualification(directory, *, control_validator=None, scope=None):
    from check_nixl_smoke import validate_kernel_path
    from check_p2p_smoke import compare

    def identities(records):
        return sorted(
            (w["dcp_rank"], w["host"], w["pid"], w["gpu_uuid"], w["kv_capacity"])
            for w in records
        )

    docs, manifests, paths, api = {}, {}, {}, {}
    for label in ("nccl", "nixl", "nccl-restored"):
        backend = "nixl" if label == "nixl" else "nccl"
        point = directory / label
        info = json.loads((point / "run_manifest.json").read_text())
        if info.get("qualification_method") != SHARED_METHOD:
            raise ValueError("Missing single-instance qualification provenance")
        validate_shared_workers(
            info["workers"], backend, control_validator=control_validator
        )
        manifests[label] = info
        docs[label] = json.loads((point / "generations.json").read_text())
        if len(docs[label]["outputs"]) != 9 or any(
            len(output["token_ids"]) != 32 for output in docs[label]["outputs"]
        ):
            raise ValueError("Expected all nine 32-token qualification generations")
        paths[label], api[label] = worker_kernel_counts(point / "traces", world=16)
        for counts in paths[label]:
            validate_kernel_path(backend, counts)
        for key in (
            "source_sha256",
            "model",
            "max_model_len",
            "kv_cache_memory_bytes",
            "tp",
            "dcp",
        ):
            if docs[label][key] != docs["nccl"][key]:
                raise ValueError(f"Qualification controls differ: {key}")
        for key in (
            "image_sha256",
            "source_commit",
            "source_sha256",
            "config_sha256",
            "data_manifest_sha256",
            "harness_sha256",
            "job_id",
        ):
            if not info[key] or info[key] != manifests["nccl"][key]:
                raise ValueError(f"Qualification provenance differs: {key}")
        if identities(info["workers"]) != identities(manifests["nccl"]["workers"]):
            raise ValueError(
                "Qualification did not retain the same model workers/KV capacity"
            )
    for rank in (0, 1):
        if "Using network IB" not in (directory / f"server-rank{rank}.log").read_text():
            raise ValueError("NCCL IB network not confirmed")
    if docs["nccl"] != docs["nccl-restored"]:
        raise ValueError(
            "Restored NCCL must reproduce every output and logprob exactly"
        )
    result = {
        "passed": True,
        "method": SHARED_METHOD,
        "numerical": compare(docs["nccl"], docs["nixl"], treatment_backend="nixl"),
        "nccl_restoration_exact": True,
        "worker_kernel_counts": paths,
        "api_server_kernel_counts": api,
        "checker_sha256": {
            name: sha(Path(__file__).parent / name)
            for name in (
                "nixl_dsv3_switch.py",
                "nixl_dsv3.py",
                "nixl_rdma_model.py",
                "check_p2p_smoke.py",
                "check_nixl_smoke.py",
            )
        },
        "scope": scope
        or "Nine sequential full-model generation cases with identical initialized weights and communicators; standard production DCP functions; inactive NIXL registration retained in NCCL correctness arms. Bounded batch4/16/32 dispatch traces. Timing uses fresh servers without switching.",
        "limitation": "Fresh-server numerical variation exists in both backends; this is a bounded integration check, not a model accuracy evaluation.",
    }
    save(directory / "validation.json", result)
    print(json.dumps(result, indent=2), flush=True)


def run_shared_qualification(
    args,
    manifest,
    *,
    control_validator=validate_controls,
    qualifier=qualify,
    drain_fn=drain,
    scope=None,
):
    from check_nixl_smoke import validate_kernel_path

    for index, (label, mode) in enumerate(
        (
            ("nccl", "nccl-standard"),
            ("nixl", "nixl"),
            ("nccl-restored", "nccl-standard"),
        )
    ):
        drain_fn(args.url)
        workers = request(
            args.url,
            "/collective_rpc",
            {"method": "dsv3_switch", "args": [mode], "timeout": 600},
            timeout=700,
        )["results"]
        backend = "nixl" if mode == "nixl" else "nccl"
        validate_shared_workers(workers, backend, control_validator=control_validator)
        arm = copy(args)
        arm.backend = backend
        arm.directory = args.directory / label
        arm.directory.mkdir()
        save(
            arm.directory / "run_manifest.json",
            {
                **manifest,
                "workers": workers,
                "backend": backend,
                "qualification_method": SHARED_METHOD,
                "timing_eligible": False,
            },
        )
        before = set((args.directory / "traces").glob("*.pt.trace.json*"))
        prefix = f"qualification{index}"
        qualifier(arm, profile_prefix=prefix)
        trace_dir = arm.directory / "traces"
        trace_dir.mkdir()
        links = []
        for trace in sorted(
            set((args.directory / "traces").glob("*.pt.trace.json*")) - before
        ):
            destination = trace_dir / trace.name.removeprefix(prefix + "_")
            destination.hardlink_to(trace)
            links.append(
                {"original": str(trace), "link": str(destination), "sha256": sha(trace)}
            )
        save(arm.directory / "trace-links.json", links)
        paths, api = worker_kernel_counts(trace_dir, world=16)
        for counts in paths:
            validate_kernel_path(backend, counts)
        save(
            arm.directory / "dispatch.json",
            {"workers": paths, "api": api, "passed": True},
        )
        save(arm.directory / "pass-complete.json", {"passed": True})
    check_shared_qualification(
        args.directory, control_validator=control_validator, scope=scope
    )


def run_switch_diagnostic(args, manifest):
    from check_nixl_smoke import validate_kernel_path
    from check_p2p_smoke import compare

    chunked_reference = request(
        args.url,
        "/collective_rpc",
        {"method": "dsv3_validate_chunked_reference", "timeout": 600},
        timeout=700,
    )["results"]
    if len(chunked_reference) != 16 or not all(r["passed"] for r in chunked_reference):
        raise ValueError("Chunked NCCL reference failed its exact functional test")
    save(args.directory / "chunked-reference-validation.json", chunked_reference)
    order = (
        "nixl",
        "nccl-merge-first",
        "nixl",
        "nccl-standard",
        "nixl",
        "nccl-standard",
    )
    documents = []
    for index, mode in enumerate(order):
        drain(args.url)
        workers = request(
            args.url,
            "/collective_rpc",
            {"method": "dsv3_switch", "args": [mode], "timeout": 600},
            timeout=700,
        )["results"]
        validate_controls(workers)
        expected = 61 if mode == "nccl-standard" else 0
        if len(workers) != 16 or any(
            w["diagnostic"]["mode"] != mode
            or w["diagnostic"]["projection_first_capable_layers"] != expected
            for w in workers
        ):
            raise ValueError("Not all model layers switched")
        arm = copy(args)
        arm.directory = args.directory / f"{index}-{mode}"
        arm.directory.mkdir()
        arm.backend = "nixl" if mode == "nixl" else "nccl"
        save(
            arm.directory / "run_manifest.json",
            {
                **manifest,
                "workers": workers,
                "backend": arm.backend,
                "diagnostic_mode": mode,
                "performance_eligible": False,
            },
        )
        before = set((args.directory / "traces").glob("*.pt.trace.json*"))
        qualify(arm, profile_prefix=f"switch{index}")
        trace_dir = arm.directory / "traces"
        trace_dir.mkdir()
        links = []
        for trace in sorted(
            set((args.directory / "traces").glob("*.pt.trace.json*")) - before
        ):
            destination = trace_dir / trace.name.removeprefix(f"switch{index}_")
            destination.hardlink_to(trace)
            links.append(
                {"original": str(trace), "link": str(destination), "sha256": sha(trace)}
            )
        save(arm.directory / "trace-links.json", links)
        paths, api = worker_kernel_counts(trace_dir, world=16)
        for counts in paths:
            validate_kernel_path(arm.backend, counts)
        save(
            arm.directory / "dispatch.json",
            {"workers": paths, "api": api, "passed": True},
        )
        import json

        documents.append(json.loads((arm.directory / "generations.json").read_text()))
        save(arm.directory / "pass-complete.json", {"passed": True})
    comparisons = {}
    for name, left, right in (
        ("same-order-nccl-vs-nixl", 1, 2),
        ("nixl-restored-after-nccl", 0, 2),
        ("nixl-restored-after-projection", 0, 4),
        ("standard-nccl-restored", 3, 5),
        ("standard-nccl-vs-nixl", 3, 4),
    ):
        control, treatment = deepcopy(documents[left]), deepcopy(documents[right])
        control.update(direct_a2a="0", nixl_a2a="0")
        treatment.update(direct_a2a="0", nixl_a2a="1")
        try:
            result = {
                "passed": True,
                "numerical": compare(control, treatment, treatment_backend="nixl"),
            }
        except ValueError as error:
            result = {"passed": False, "error": str(error)}
        comparisons[name] = {
            **result,
            "arms": [left, right],
            "flag_labels_normalized_only": True,
        }
    save(
        args.directory / "diagnostic-summary.json",
        {
            "comparisons": comparisons,
            "performance_eligible": False,
        },
    )
