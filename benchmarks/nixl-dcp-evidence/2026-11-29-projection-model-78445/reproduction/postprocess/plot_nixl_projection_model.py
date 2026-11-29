"""Validate complete paired Mooncake replays and emit a compact PR report."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

import kv_usage
from nixl_dsv3 import sha
from nixl_mooncake import check_replay
from nixl_projection_model import validate_workers
from nixl_rdma_model import save
from plot_nixl_dsv3 import health, scheduler_stats


def load_results(root, audit):
    rows, fixed, placement = [], None, None
    for repeat in (1, 2):
        for backend in ("nccl", "before", "after"):
            parent = root / f"repeat{repeat}-{backend}"
            info = json.loads((parent / "run_manifest.json").read_text())
            assert json.loads((parent / "pass-complete.json").read_text())["passed"]
            validate_workers(info["workers"], backend)
            assert info["policy"] == backend
            current = {
                k: info[k]
                for k in (
                    "source_commit",
                    "source_sha256",
                    "image_sha256",
                    "config_sha256",
                    "data_manifest_sha256",
                    "harness_sha256",
                    "prompt_audit_sha256",
                    "warmup_prompts_sha256",
                )
            }
            current["qualification_bridge"] = info["qualification_bridge"]
            current["kv_capacity_per_rank"] = info["workers"][0]["kv_capacity"]
            hosts = sorted(
                (w["dcp_rank"], w["host"], w["gpu_uuid"]) for w in info["workers"]
            )
            if fixed is None:
                fixed, placement = current, hosts
            if fixed != current or placement != hosts:
                raise ValueError("Paired controls or placement differ")
            for concurrency in (16, 64):
                point = parent / f"c{concurrency}"
                done = json.loads((point / "completed.json").read_text())
                meta = json.loads((point / "measurement_manifest.json").read_text())
                if (
                    not done["passed"]
                    or done["pilot"]
                    or done["requests"] != len(audit["records"])
                ):
                    raise ValueError("Incomplete measured replay")
                if (meta["backend"], meta["repetition"], meta["concurrency"]) != (
                    "nccl" if backend == "nccl" else "nixl",
                    repeat,
                    concurrency,
                ):
                    raise ValueError("Measurement identity mismatch")
                if meta["dataset_sha256"] != audit["trace_sha256"] or meta[
                    "pass_manifest_sha256"
                ] != sha(parent / "run_manifest.json"):
                    raise ValueError("Measurement provenance mismatch")
                if json.loads(
                    (point / "cache-reset-before-measurement.json").read_text()
                )["reset"] != {"success": True}:
                    raise ValueError("Prefix cache was not cleared")
                for node in (0, 1):
                    name = f"server-rank{node}.log"
                    start, end = (
                        meta["server_log_begin_offsets"][name],
                        done["server_log_end_offsets"][name],
                    )
                    with (parent / name).open("rb") as source:
                        source.seek(start)
                        text = source.read(end - start).decode(errors="replace")
                    if re.search(
                        r"Capturing CUDA graphs|Compiling.*graph|torch\.compile takes|Dynamo bytecode transform|JIT compilation|Building JIT module|Triton autotuning",
                        text,
                    ):
                        raise ValueError(
                            f"Compilation/capture during measurement: {point}/{name}"
                        )
                    if "Using network IB" not in (parent / name).read_text():
                        raise ValueError("NCCL RDMA transport not confirmed")
                requests = kv_usage.read_jsonl(point / "aiperf/profile_export.jsonl")
                check_replay(requests, audit["records"])
                summary = json.loads(
                    (point / "aiperf/profile_export_aiperf.json").read_text()
                )
                if summary["request_count"]["avg"] != len(requests) or summary.get(
                    "error_request_count", {}
                ).get("avg", 0):
                    raise ValueError("Client reported errors")
                samples = kv_usage.read_jsonl(point / "kv_usage.jsonl")
                usage = kv_usage.summarize(samples, requests, 1)
                if len(usage["engines"]) != 1:
                    raise ValueError("Expected one engine")
                kv = next(iter(usage["engines"].values()))
                if kv["coverage_fraction"] < 0.95:
                    raise ValueError("Insufficient KV coverage")
                before = json.loads((point / "counters-before.json").read_text())[
                    "values"
                ]
                after = json.loads((point / "counters-after.json").read_text())[
                    "values"
                ]
                delta = {k: after[k] - before[k] for k in before}
                if (
                    delta != done["counter_deltas"]
                    or any(v < 0 for v in delta.values())
                    or delta["prefix_cache_queries_total"] <= 0
                    or delta["prefix_cache_hits_total"] <= 0
                ):
                    raise ValueError("Invalid cache/preemption counters")
                if (
                    delta["prefix_cache_hits_total"]
                    > delta["prefix_cache_queries_total"]
                ):
                    raise ValueError("Cache hits exceed queries")
                sched = scheduler_stats(samples, usage)
                histograms = json.loads((point / "query-histograms.json").read_text())
                assert len(histograms) == 16 and {r["rank"] for r in histograms} == set(
                    range(16)
                )
                assert all(
                    h["query_rows"] == histograms[0]["query_rows"] for h in histograms
                )
                histogram = {int(k): v for k, v in histograms[0]["query_rows"].items()}
                calls = sum(histogram.values())
                assert calls > 0
                row = {
                    "backend": backend,
                    "query_calls": calls,
                    "query_rows_mean": sum(k * v for k, v in histogram.items()) / calls,
                    "query_calls_lt8_fraction": sum(
                        v for k, v in histogram.items() if k < 8
                    )
                    / calls,
                    "tpot_p95_ms": summary["inter_token_latency"]["p95"],
                    "tpot_p99_ms": summary["inter_token_latency"]["p99"],
                    "workspace_bytes_rank0": sum(
                        w["bytes"] for w in info["workers"][0]["workspaces"]
                    ),
                    "gathered_weights_bytes_rank0": info["workers"][0]["projection"][
                        "gathered_weight_storage_bytes"
                    ],
                    "allocated_bytes_rank0": info["workers"][0]["gpu_memory"][
                        "allocated"
                    ],
                    "repeat": repeat,
                    "concurrency": concurrency,
                    "requests": len(requests),
                    "throughput_tok_s": summary["output_token_throughput"]["avg"],
                    "interactivity_tok_s_user": summary[
                        "output_token_throughput_per_user"
                    ]["avg"],
                    "ttft_median_ms": summary["time_to_first_token"]["p50"],
                    "ttft_p95_ms": summary["time_to_first_token"]["p95"],
                    "latency_median_ms": summary["request_latency"]["p50"],
                    "kv_mean_percent": kv["time_weighted_mean_percent"],
                    "kv_peak_percent": kv["sampled_peak_percent"],
                    "kv_coverage": kv["coverage_fraction"],
                    "prefix_hit_percent": 100
                    * delta["prefix_cache_hits_total"]
                    / delta["prefix_cache_queries_total"],
                    "preemptions": delta["num_preemptions_total"],
                    "running_mean": sched["num_requests_running"]["time_weighted_mean"],
                    "waiting_mean": sched["num_requests_waiting"]["time_weighted_mean"],
                    "measurement_seconds": (
                        usage["request_end_ns"] - usage["request_start_ns"]
                    )
                    / 1e9,
                }
                if any(
                    not math.isfinite(v)
                    for v in row.values()
                    if isinstance(v, (int, float))
                ):
                    raise ValueError("Nonfinite result")
                row["throughput_tok_s_gpu"] = row["throughput_tok_s"] / 16
                rows.append(row)
    return rows, fixed, placement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert (args.run / "job-complete").exists()
    audit = json.loads(args.audit.read_text())
    rows, provenance, placement = load_results(args.run, audit)
    assert provenance["prompt_audit_sha256"] == sha(args.audit)
    run_paths = dict(
        line.split("=", 1)
        for line in (args.run / "provenance.txt").read_text().splitlines()
    )
    qualification = json.loads(
        (Path(run_paths["qualification"]) / "validation.json").read_text()
    )
    assert qualification["passed"]
    assert qualification["same_order_outputs_and_logprobs_exact"]
    assert qualification["cross_order_difference_accepted_for_performance"]
    hardware = health(args.run)
    args.output.mkdir(exist_ok=False)
    save(
        args.output / "results.json",
        {
            "passed": True,
            "rows": rows,
            "provenance": provenance,
            "placement": placement,
            "health": hardware,
            "qualification": qualification,
        },
    )
    with (args.output / "results.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policies = [
        ("nccl", "NCCL", "#0072B2"),
        ("before", "NIXL before", "#D55E00"),
        ("after", "NIXL after", "#009E73"),
    ]
    metrics = [
        ("throughput_tok_s_gpu", "Output tokens/s/GPU"),
        ("interactivity_tok_s_user", "Output tokens/s/user"),
        ("tpot_p95_ms", "P95 per-request TPOT (ms)"),
        ("ttft_p95_ms", "P95 TTFT (ms)"),
        ("kv_peak_percent", "Peak sampled KV occupancy (%)"),
        ("query_rows_mean", "Mean query rows per DCP call"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, (metric, label) in zip(axes.flat, metrics):
        for i, (policy, legend, color) in enumerate(policies):
            groups = [
                [
                    r[metric]
                    for r in rows
                    if r["backend"] == policy and r["concurrency"] == c
                ]
                for c in (16, 64)
            ]
            means = [statistics.mean(g) for g in groups]
            ax.errorbar(
                [j + (i - 1) * 0.08 for j in (0, 1)],
                means,
                yerr=[
                    [m - min(g) for g, m in zip(groups, means)],
                    [max(g) - m for g, m in zip(groups, means)],
                ],
                color=color,
                label=legend,
                marker="o",
                capsize=4,
            )
        ax.set_xticks([0, 1], ["16", "64"])
        ax.set_xlabel("Offered concurrency")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=0)
    axes[0, 0].legend()
    count = len(audit["records"])
    fig.suptitle(
        f"DeepSeek-V3 FP8 · 2 × 8 H100 · TP16/DCP16 · {count}-request Mooncake prefix\nTwo repeats on one pair; bars show range, not confidence intervals",
        fontsize=11,
    )
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"comparison.{ext}", dpi=180)
    lines = [
        "| Concurrency | NCCL tok/s/GPU | NIXL before | NIXL after | Before/after paired ratio |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in (16, 64):
        selected = {
            p: [r for r in rows if r["backend"] == p and r["concurrency"] == c]
            for p, _, _ in policies
        }
        means = [
            statistics.mean(r["throughput_tok_s_gpu"] for r in selected[p])
            for p, _, _ in policies
        ]
        ratio = statistics.geometric_mean(
            a["throughput_tok_s_gpu"] / b["throughput_tok_s_gpu"]
            for a, b in zip(selected["before"], selected["after"])
        )
        lines.append(
            f"| {c} | {means[0]:.3f} | {means[1]:.3f} | {means[2]:.3f} | {ratio:.3f}× |"
        )
    text = "\n".join(lines) + "\n\n"
    text += (
        f"Each cell replays the same {count} complete requests, selected once as a contiguous prefix of the existing 3,250-request filtered trace. No input/output length or hash was changed. This is a subset study, not the full-trace result. "
        "KV budget is 16 GiB/rank for every arm. NCCL keeps its upstream projection threshold; NIXL before/after are fixed experimental policies with independent allocation. "
        "Both NIXL policies use mapped local stores and RDMA puts remotely. Other collectives use NCCL. This compares complete serving paths, not equal-byte transport speed. "
        "Same-order NIXL/NCCL numerical checks pass exactly. Differences between projection orders were explicitly accepted for this performance study after diagnostic77210; this report does not establish equivalent task accuracy. "
        "Inspect results.csv for memory, cache hits, scheduler metrics, tails and preemptions. Complement with kernel microbenchmarks77121/77128; H100 results do not establish B200 policy. Final policy remains for discussion.\n"
    )
    (args.output / "README.md").write_text(text + "\n![Comparison](comparison.png)\n")
    (args.output / "table.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"passed": True, "output": str(args.output), "cells": len(rows)}))


if __name__ == "__main__":
    main()
