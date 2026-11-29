"""Validate and plot the paired 16-H100 DeepSeek-V3 serving experiment."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

import kv_usage
from nixl_dsv3 import sha, validate_controls
from nixl_rdma_model import save, validate_evidence

LENGTHS = (8192, 65536, 122880)
CONCURRENCIES = (1, 4, 16, 32)
BACKENDS = ("nccl", "nixl")


def health(directory):
    records = []
    for node in (0, 1):
        initial = json.loads(
            (directory / f"preflight-node{node}.json").read_text()
        )
        if not initial["passed"]:
            raise ValueError(f"Failed initial GPU health: node{node}")
        per_gpu = {
            i: {
                "samples": 0,
                "fault_samples": 0,
                "software_thermal_samples": 0,
                "max_temperature_c": 0,
                "active_sm_mhz": [],
                "power_w": [],
            }
            for i in range(8)
        }
        with (directory / f"telemetry-node{node}.csv").open() as source:
            for row in list(csv.reader(source))[1:]:
                if len(row) != 7:
                    raise ValueError("Malformed GPU telemetry row")
                _, gpu, temperature, clock, utilization, reasons, power = row
                data = per_gpu[int(gpu)]
                data["samples"] += 1
                data["fault_samples"] += bool(int(reasons.strip(), 16) & 0xC8)
                data["software_thermal_samples"] += bool(int(reasons.strip(), 16) & 0x20)
                data["max_temperature_c"] = max(
                    data["max_temperature_c"], int(temperature)
                )
                data["power_w"].append(float(power.split()[0]))
                if int(utilization.split()[0]) >= 80:
                    data["active_sm_mhz"].append(int(clock.split()[0]))
        if any(not d["samples"] or d["fault_samples"] for d in per_gpu.values()):
            raise ValueError("Missing GPU telemetry or hardware slowdown")
        records.append({"node": node, "gpus": per_gpu})
    return records


def scheduler_stats(samples, usage):
    start, end = usage["request_start_ns"], usage["request_end_ns"]
    result = {}
    for name in ("num_requests_running", "num_requests_waiting"):
        converted = []
        for sample in samples:
            values = sample.get("scheduler", {}).get(name)
            converted.append(
                {
                    "timestamp_ns": sample["timestamp_ns"],
                    **({"values": values} if values else {}),
                }
            )
        # The integrator is unit-agnostic apart from its percent labels.
        request = {
            "metadata": {
                "benchmark_phase": "profiling",
                "request_start_ns": start,
                "request_end_ns": end,
            }
        }
        integrated = kv_usage.summarize(converted, [request], 1)
        if len(integrated["engines"]) != 1:
            raise ValueError("Ambiguous scheduler metric labels")
        value = next(iter(integrated["engines"].values()))
        if value["coverage_fraction"] < 0.95:
            raise ValueError("Insufficient scheduler sampling coverage")
        result[name] = {
            "time_weighted_mean": value["time_weighted_mean_percent"] / 100,
            "sampled_peak": value["sampled_peak_percent"] / 100,
        }
    return result


def load_results(directory):
    rows, provenance, placement = [], None, None
    for repeat in (1, 2):
        for backend in BACKENDS:
            parent = directory / f"repeat{repeat}-{backend}"
            info = json.loads((parent / "run_manifest.json").read_text())
            if not json.loads((parent / "pass-complete.json").read_text())["passed"]:
                raise ValueError("Incomplete backend pass")
            validate_evidence(info["workers"], backend, 8)
            validate_controls(info["workers"])
            current = {
                k: info[k]
                for k in (
                    "source_commit",
                    "source_sha256",
                    "image_sha256",
                    "config_sha256",
                    "data_manifest_sha256",
                    "harness_sha256",
                )
            }
            current["kv_capacity_per_rank"] = info["workers"][0]["kv_capacity"]
            positions = sorted(
                (w["host"], w["gpu_uuid"], w["tp_rank"]) for w in info["workers"]
            )
            if provenance is None:
                provenance, placement = current, positions
            if (
                current != provenance
                or positions != placement
                or not all(current.values())
            ):
                raise ValueError(
                    "Paired backend provenance/placement/capacity mismatch"
                )
            for length in LENGTHS:
                for concurrency in CONCURRENCIES:
                    point = parent / f"input{length}-c{concurrency}"
                    done = json.loads((point / "completed.json").read_text())
                    meta = json.loads((point / "measurement_manifest.json").read_text())
                    count = max(16, 4 * concurrency)
                    if (
                        done.get("passed") is not True
                        or done["requests"] != count
                        or meta["pass_manifest_sha256"]
                        != sha(parent / "run_manifest.json")
                    ):
                        raise ValueError("Incomplete or mismatched measurement")
                    if (
                        meta["backend"],
                        meta["repetition"],
                        meta["input_tokens"],
                        meta["concurrency"],
                    ) != (backend, repeat, length, concurrency):
                        raise ValueError("Measurement controls differ")
                    if meta["selected_requests_sha256"] != sha(
                        point / "requests.jsonl"
                    ):
                        raise ValueError("Measured request dataset changed")
                    for node in (0, 1):
                        name = f"server-rank{node}.log"
                        with (parent / name).open("rb") as source:
                            begin, finish = (
                                meta["server_log_begin_offsets"][name],
                                done["server_log_end_offsets"][name],
                            )
                            source.seek(begin)
                            log = source.read(finish - begin).decode(errors="replace")
                        if re.search(
                            r"Capturing CUDA graphs|Compiling.*graph|torch\.compile takes|"
                            r"Dynamo bytecode transform|JIT compilation|Building JIT module|"
                            r"Triton autotuning",
                            log,
                        ):
                            raise ValueError(
                                f"Compilation/capture during measured cell: {point}/{name}"
                            )
                    summary = json.loads(
                        (point / "aiperf/profile_export_aiperf.json").read_text()
                    )
                    requests = [
                        r
                        for r in kv_usage.read_jsonl(
                            point / "aiperf/profile_export.jsonl"
                        )
                        if r["metadata"]["benchmark_phase"] == "profiling"
                    ]
                    if (
                        len(requests) != count
                        or summary["request_count"]["avg"] != count
                        or summary.get("error_request_count", {}).get("avg", 0)
                    ):
                        raise ValueError("Failed request count")
                    for request in requests:
                        if (
                            request.get("error")
                            or request["metrics"]["input_sequence_length"]["value"]
                            != length
                            or request["metrics"]["output_sequence_length"]["value"]
                            != 512
                        ):
                            raise ValueError("Invalid measured request tokens")
                    samples = kv_usage.read_jsonl(point / "kv_usage.jsonl")
                    usage = kv_usage.summarize(samples, requests, 1)
                    if len(usage["engines"]) != 1:
                        raise ValueError("Ambiguous KV metrics")
                    engine = next(iter(usage["engines"].values()))
                    if engine["coverage_fraction"] < 0.95:
                        raise ValueError("Insufficient KV sample coverage")
                    before = json.loads(
                        (point / "drained-after-warmup.json").read_text()
                    )
                    after = json.loads(
                        (point / "drained-after-measurement.json").read_text()
                    )
                    preemptions = sum(
                        after["scheduler"]["num_preemptions_total"].values()
                    ) - sum(before["scheduler"]["num_preemptions_total"].values())
                    if preemptions < 0:
                        raise ValueError("Preemption counter reset during measurement")
                    throughput = summary["output_token_throughput"]["avg"]
                    interactivity = summary["output_token_throughput_per_user"]["avg"]
                    if any(
                        not math.isfinite(v) or v <= 0
                        for v in (throughput, interactivity)
                    ):
                        raise ValueError("Invalid performance value")
                    sched = scheduler_stats(samples, usage)
                    rows.append(
                        {
                            "backend": backend,
                            "repetition": repeat,
                            "input_tokens": length,
                            "concurrency": concurrency,
                            "requests": count,
                            "output_tokens": count * 512,
                            "throughput_tok_s": throughput,
                            "throughput_tok_s_gpu": throughput / 16,
                            "interactivity_tok_s_user": interactivity,
                            "ttft_median_ms": summary["time_to_first_token"]["p50"],
                            "ttft_p95_ms": summary["time_to_first_token"]["p95"],
                            "tpot_median_ms": summary["inter_token_latency"]["p50"],
                            "tpot_p95_ms": summary["inter_token_latency"]["p95"],
                            "kv_mean_percent": engine["time_weighted_mean_percent"],
                            "kv_peak_percent": engine["sampled_peak_percent"],
                            "kv_coverage_fraction": engine["coverage_fraction"],
                            "running_mean": sched["num_requests_running"][
                                "time_weighted_mean"
                            ],
                            "waiting_mean": sched["num_requests_waiting"][
                                "time_weighted_mean"
                            ],
                            "waiting_peak": sched["num_requests_waiting"][
                                "sampled_peak"
                            ],
                            "preemptions": preemptions,
                            "request_dataset_sha256": meta["selected_requests_sha256"],
                        }
                    )
    for length in LENGTHS:
        for concurrency in CONCURRENCIES:
            hashes = {
                r["request_dataset_sha256"]
                for r in rows
                if (r["input_tokens"], r["concurrency"]) == (length, concurrency)
            }
            if len(hashes) != 1:
                raise ValueError("Paired arms used different request subsets")
    return rows, {**provenance, "placement": placement}


def paired(rows):
    output = []
    for length in LENGTHS:
        for concurrency in CONCURRENCIES:
            ratios = []
            for repeat in (1, 2):
                point = {
                    r["backend"]: r
                    for r in rows
                    if (r["input_tokens"], r["concurrency"], r["repetition"])
                    == (length, concurrency, repeat)
                }
                ratios.append(
                    point["nixl"]["throughput_tok_s"]
                    / point["nccl"]["throughput_tok_s"]
                )
            output.append(
                {
                    "input_tokens": length,
                    "concurrency": concurrency,
                    "repeat_ratios": ratios,
                    "geomean_ratio": statistics.geometric_mean(ratios),
                }
            )
    return output


def plot(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"nccl": "#2979b6", "nixl": "#239568"}
    styles = {
        "nccl": {
            "marker": "o",
            "markersize": 7,
            "markerfacecolor": "none",
            "linestyle": "--",
        },
        "nixl": {"marker": "s", "markersize": 4, "linestyle": "-"},
    }
    for name, ylabel in (
        ("throughput_tok_s_gpu", "Output tokens/s/GPU"),
        ("interactivity_tok_s_user", "Output tokens/s/user (excluding TTFT)"),
        ("kv_mean_percent", "Mean live KV usage (%)"),
        ("kv_peak_percent", "Peak sampled live KV usage (%)"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for ax, length in zip(axes, LENGTHS):
            for backend in BACKENDS:
                values = [
                    [
                        r[name]
                        for r in rows
                        if (r["input_tokens"], r["concurrency"], r["backend"])
                        == (length, c, backend)
                    ]
                    for c in CONCURRENCIES
                ]
                means = [statistics.mean(v) for v in values]
                ax.errorbar(
                    CONCURRENCIES,
                    means,
                    yerr=[
                        [m - min(v) for m, v in zip(means, values)],
                        [max(v) - m for m, v in zip(means, values)],
                    ],
                    capsize=4,
                    label=backend.upper(),
                    color=colors[backend],
                    **styles[backend],
                )
            ax.set(
                title=f"{length // 1024}K input / 512 output",
                xlabel="Offered concurrency",
                ylabel=ylabel,
            )
            ax.set_xscale("log", base=2)
            ax.set_xticks(CONCURRENCIES, CONCURRENCIES)
            if name.startswith("kv_"):
                ax.set_ylim(0, 100)
            ax.grid(alpha=0.2)
            ax.legend()
        fig.suptitle(
            "DeepSeek-V3 FP8 · 2 × 8 H100 · TP16/DCP16 · two repeats, range shown"
        )
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"{name}.{suffix}", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, length in zip(axes, LENGTHS):
        for backend in BACKENDS:
            x, y = [], []
            for c in CONCURRENCIES:
                values = [
                    r
                    for r in rows
                    if (r["input_tokens"], r["concurrency"], r["backend"])
                    == (length, c, backend)
                ]
                x.append(statistics.mean(r["interactivity_tok_s_user"] for r in values))
                y.append(statistics.mean(r["throughput_tok_s_gpu"] for r in values))
                ax.annotate(
                    f"c{c}",
                    (x[-1], y[-1]),
                    xytext=(5, -13 if backend == "nccl" else 6),
                    textcoords="offset points",
                    fontsize=8,
                    color=colors[backend],
                )
                ax.scatter(
                    [r["interactivity_tok_s_user"] for r in values],
                    [r["throughput_tok_s_gpu"] for r in values],
                    s=10,
                    alpha=0.4,
                    color=colors[backend],
                )
            ax.plot(
                x, y, label=backend.upper(), color=colors[backend], **styles[backend]
            )
        ax.set(
            title=f"{length // 1024}K input",
            xlabel="Output tokens/s/user (excluding TTFT)",
            ylabel="Output tokens/s/GPU",
        )
        ax.grid(alpha=0.2)
        ax.margins(x=0.12, y=0.13)
        ax.legend()
    fig.suptitle(
        "DeepSeek-V3 FP8 · 2 × 8 H100 · TP16/DCP16 · 512 output tokens\n"
        "Means and individual repeats; c = offered concurrency"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"throughput-interactivity.{suffix}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    points = paired(rows)
    all_ratios = [ratio for point in points for ratio in point["repeat_ratios"]]
    ratio_limits = (
        min(0.985, min(all_ratios) - 0.015),
        max(1.015, max(all_ratios) + 0.02),
    )
    for ax, length in zip(axes, LENGTHS):
        for record in [p for p in points if p["input_tokens"] == length]:
            c, values = record["concurrency"], record["repeat_ratios"]
            ax.scatter([c, c], values, color=colors["nixl"], alpha=0.5)
            ax.scatter([c], [record["geomean_ratio"]], marker="D", color="black")
        ax.axhline(1, color="gray", linestyle="--")
        ax.set(
            title=f"{length // 1024}K input",
            xlabel="Offered concurrency",
            ylabel="NIXL / NCCL throughput",
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(CONCURRENCIES, CONCURRENCIES)
        ax.set_ylim(*ratio_limits)
        ax.grid(alpha=0.2)
    fig.suptitle(
        "DeepSeek-V3 FP8 · 2 × 8 H100 · TP16/DCP16\n"
        "Paired repeat ratios; black diamonds = geometric mean"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"paired-throughput-ratio.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.directory / "job-complete").exists():
        raise ValueError("Benchmark job has not completed")
    gpu_health = health(args.directory)
    rows, provenance = load_results(args.directory)
    args.output.mkdir(parents=True, exist_ok=False)
    save(
        args.output / "results.json",
        {"provenance": provenance, "rows": rows, "paired": paired(rows)},
    )
    save(args.output / "health.json", gpu_health)
    with (args.output / "results.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output)


if __name__ == "__main__":
    main()
