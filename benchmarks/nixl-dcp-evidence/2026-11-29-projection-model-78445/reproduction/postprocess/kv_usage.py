"""Sample vLLM cache occupancy and summarize the AIperf profiling request window.

Use the same one-second sampling in every comparison arm. Preserve engine labels,
raw samples and failures. Means use trapezoids between adjacent valid samples;
gaps longer than 2.5 intervals are excluded and reported in coverage.
"""

import argparse
import json
import math
import re
import signal
import threading
import time
import urllib.request
from pathlib import Path

METRIC = re.compile(r"^vllm:kv_cache_usage_perc(\{.*\})?\s+(\S+)(?:\s+.*)?$")
SCHEDULER = re.compile(
    r"^vllm:(num_requests_running|num_requests_waiting|num_preemptions_total)"
    r"(\{.*\})?\s+(\S+)(?:\s+.*)?$"
)


def parse_scheduler(text):
    values = {}
    for line in text.splitlines():
        match = SCHEDULER.fullmatch(line)
        if match:
            name, labels, raw = match.groups()
            value = float(raw)
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid scheduler metric")
            values.setdefault(name, {})[labels or "{}"] = value
    if set(values) != {"num_requests_running", "num_requests_waiting", "num_preemptions_total"}:
        raise ValueError("Missing scheduler metrics")
    return values


def parse_metrics(text):
    values = {}
    for line in text.splitlines():
        match = METRIC.fullmatch(line)
        if match is None:
            continue
        labels, raw = match.groups()
        labels = labels or "{}"
        value = float(raw)
        if not math.isfinite(value) or not 0 <= value <= 1 or labels in values:
            raise ValueError("Invalid or duplicate KV occupancy gauge")
        values[labels] = value
    if not values:
        raise ValueError("vllm:kv_cache_usage_perc is missing")
    return values


def collect(url, output, interval, scheduler=False):
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    with output.open("x") as destination:
        while not stop.is_set():
            monotonic = time.monotonic()
            sent = time.time_ns()
            sample = {"request_sent_ns": sent, "interval_s": interval}
            try:
                with urllib.request.urlopen(
                    url, timeout=min(interval, 0.8)
                ) as response:
                    text = response.read().decode()
                    sample["values"] = parse_metrics(text)
                    if scheduler:
                        sample["scheduler"] = parse_scheduler(text)
            except Exception as exc:
                sample["error"] = f"{type(exc).__name__}: {exc}"
            received = time.time_ns()
            sample["response_received_ns"] = received
            sample["timestamp_ns"] = (sent + received) // 2
            destination.write(json.dumps(sample) + "\n")
            destination.flush()
            stop.wait(max(0, interval - (time.monotonic() - monotonic)))


def summarize(samples, requests, interval):
    profiling = [r for r in requests if r["metadata"]["benchmark_phase"] == "profiling"]
    if not profiling or any(r.get("error") for r in profiling):
        raise ValueError("Expected successful AIperf profiling requests")
    start = min(r["metadata"]["request_start_ns"] for r in profiling)
    end = max(r["metadata"]["request_end_ns"] for r in profiling)
    if end <= start:
        raise ValueError("Invalid AIperf request window")
    samples = sorted(samples, key=lambda s: s["timestamp_ns"])
    if any(
        b["timestamp_ns"] <= a["timestamp_ns"] for a, b in zip(samples, samples[1:])
    ):
        raise ValueError("Sample timestamps must be strictly increasing")
    engines = sorted({labels for s in samples for labels in s.get("values", {})})
    results = {}
    for engine in engines:
        area, covered = 0.0, 0
        peaks = [
            s["values"][engine]
            for s in samples
            if start <= s["timestamp_ns"] <= end and engine in s.get("values", {})
        ]
        max_gap = 0
        for left, right in zip(samples, samples[1:]):
            a, b = left["timestamp_ns"], right["timestamp_ns"]
            lo, hi = max(a, start), min(b, end)
            if hi <= lo:
                continue
            max_gap = max(max_gap, b - a)
            if (
                b - a > 2.5 * interval * 1e9
                or engine not in left.get("values", {})
                or engine not in right.get("values", {})
            ):
                continue
            y0, y1 = left["values"][engine], right["values"][engine]
            low = y0 + (y1 - y0) * ((lo - a) / (b - a))
            high = y0 + (y1 - y0) * ((hi - a) / (b - a))
            area += (low + high) * 0.5 * (hi - lo)
            covered += hi - lo
        results[engine] = {
            "time_weighted_mean_percent": 100 * area / covered if covered else None,
            "sampled_peak_percent": 100 * max(peaks) if peaks else None,
            "coverage_fraction": covered / (end - start),
            "in_window_samples": len(peaks),
            "max_adjacent_interval_s": max_gap / 1e9,
        }
    if not results:
        raise ValueError("No valid cache occupancy samples")
    return {
        "schema_version": 1,
        "request_start_ns": start,
        "request_end_ns": end,
        "profiling_requests": len(profiling),
        "interval_s": interval,
        "max_integrated_gap_s": 2.5 * interval,
        "window_error_samples": sum(
            bool(s.get("error")) for s in samples if start <= s["timestamp_ns"] <= end
        ),
        "engines": results,
    }


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["collect", "summarize"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--url")
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--scheduler", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("Interval must be finite and positive")
    if args.operation == "collect":
        if not args.url:
            parser.error("collect requires --url")
        collect(args.url, args.output, args.interval, args.scheduler)
    else:
        if not args.samples or not args.requests:
            parser.error("summarize requires --samples and --requests")
        result = summarize(
            read_jsonl(args.samples),
            read_jsonl(args.requests),
            args.interval,
        )
        with args.output.open("x") as destination:
            json.dump(result, destination, indent=2)
            destination.write("\n")


if __name__ == "__main__":
    main()
