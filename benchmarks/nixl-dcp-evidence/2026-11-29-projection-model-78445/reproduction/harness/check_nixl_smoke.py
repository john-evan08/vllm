"""Check the three DCP model paths with the existing numerical gates.

Profiler counts describe this bounded workload only. In a direct run, DCP pack
kernels identify calls handled by the existing NCCL fallback.
"""

import argparse
import ast
import gzip
import json
from pathlib import Path
import re

from check_p2p_smoke import compare

# Direct P2P also defines an anonymous-namespace signal_kernel. Match the
# NIXL argument types in the demangled names, not the shared function name.
NIXL_PUT_KERNEL = (
    "(anonymous namespace)::put_kernel(char const*, char*, void*, void*, "
    "unsigned long, unsigned long, unsigned long, int)"
)
NIXL_SIGNAL_KERNEL = "(anonymous namespace)::signal_kernel(void*, int, int, int, bool)"


def kernel_counts(directory):
    records = []
    for path in sorted(directory.rglob("*.pt.trace.json*")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as source:
            names = [
                event.get("name", "")
                for event in json.load(source)["traceEvents"]
                if event.get("cat") == "kernel"
            ]
        counts = {
            "direct_dispatch": sum("dispatch_output_lse_kernel" in n for n in names),
            "direct_combine": sum("wait_lse_combine_kernel" in n for n in names),
            "nixl_put": names.count(NIXL_PUT_KERNEL),
            "nixl_signal": names.count(NIXL_SIGNAL_KERNEL),
            "nixl_epoch": sum("nixl_epoch_kernel(" in n for n in names),
            "nixl_fused_send": sum("nixl_pack_put_signal_kernel<" in n for n in names),
            "nixl_combine": sum("_nixl_wait_combine_kernel" in n for n in names),
            "dcp_pack": sum("_dcp_a2a_pack_send_kernel" in n for n in names),
            "dcp_unpack": sum("_dcp_a2a_unpack_combine_kernel" in n for n in names),
        }
        records.append({"trace": str(path), **counts})
    return records


def validate_kernel_path(backend, counts):
    for field in ("direct_dispatch", "direct_combine"):
        if (counts[field] > 0) != (backend == "direct"):
            raise ValueError(f"Unexpected direct path: {backend}: {counts}")
    legacy = (counts["nixl_put"], counts["nixl_signal"])
    fused = (counts["nixl_epoch"], counts["nixl_fused_send"], counts["nixl_combine"])
    if backend == "nixl":
        if any(fused):
            if any(legacy) or min(fused) == 0 or len(set(fused)) != 1:
                raise ValueError(f"Incomplete/mixed three-launch NIXL path: {counts}")
            if counts["dcp_pack"] or counts["dcp_unpack"]:
                raise ValueError(f"Unexpected separate NIXL packing/combine: {counts}")
            return
        if not all(legacy):
            raise ValueError(f"Missing NIXL path: {counts}")
    elif any(legacy) or any(fused):
        raise ValueError(f"Unexpected NIXL path: {backend}: {counts}")
    if backend != "direct" and not (counts["dcp_pack"] and counts["dcp_unpack"]):
        raise ValueError(f"Missing DCP pack/combine: {backend}: {counts}")


def validate_mapped_model_log(text, world):
    records = []
    pattern = (
        r"NIXL DCP rank (\d+): hosts=(\[.*?\]) transports=(\[.*?\]) "
        r"copy_paths=(\[.*?\]) workspace_bytes=(\d+)"
    )
    for match in re.finditer(pattern, text):
        rank = int(match[1])
        hosts, transports, paths = (ast.literal_eval(match[i]) for i in (2, 3, 4))
        expected = ["self" if peer == rank else "mapped_p2p" for peer in range(world)]
        if (
            not 0 <= rank < world
            or len(hosts) != world
            or len(set(hosts)) != 1
            or paths != expected
            or len(transports) != world
            or any(
                entries != ["self"]
                if peer == rank
                else not entries or set(entries) != {"cuda_ipc"}
                for peer, entries in enumerate(transports)
            )
        ):
            raise ValueError(f"Expected mapped local peers for rank {rank}: {match[0]}")
        records.append({"rank": rank, "hosts": hosts, "copy_paths": paths})
    if {r["rank"] for r in records} != set(range(world)):
        raise ValueError("Missing mapped-peer workspace evidence for a model rank")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--require-mapped-peers", action="store_true")
    args = parser.parse_args()
    documents, traces = {}, {}
    for name in ("nccl", "direct", "nixl"):
        prefix = args.directory / f"tp{args.tp}-{name}"
        documents[name] = json.loads(prefix.with_suffix(".json").read_text())
        traces[name] = kernel_counts(Path(f"{prefix}-traces"))
        if len(traces[name]) != args.tp:
            raise ValueError(f"Expected {args.tp} worker traces for {name}")
        for counts in traces[name]:
            validate_kernel_path(name, counts)
    control = documents["nccl"]
    for name, document in documents.items():
        for field in (
            "source_sha256",
            "model",
            "max_model_len",
            "kv_cache_memory_bytes",
        ):
            if not control.get(field) or document.get(field) != control[field]:
                raise ValueError(f"Missing/mismatched {field} in {name}")
    result = {
        "direct": compare(control, documents["direct"]),
        "nixl": compare(control, documents["nixl"], treatment_backend="nixl"),
        "worker_kernel_counts": traces,
        "scope": "Bounded generation and dispatch check, not model-wide accuracy.",
    }
    if args.require_mapped_peers:
        if any(counts["nixl_epoch"] == 0 for counts in traces["nixl"]):
            raise ValueError("Mapped-peer qualification requires three-launch traces")
        result["mapped_workspaces"] = validate_mapped_model_log(
            (args.directory / f"tp{args.tp}-nixl.log").read_text(), args.tp
        )
    with (args.directory / f"tp{args.tp}-validation.json").open("x") as destination:
        json.dump(result, destination, indent=2)
        destination.write("\n")
    print(json.dumps(result, indent=2))
    print("[validation] Three-backend numerical and kernel-path checks PASSED")


if __name__ == "__main__":
    main()
