"""Short all-GPU compute/thermal screen, separate from model benchmarks."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.device_count() == 8, torch.cuda.device_count()
    torch.set_num_threads(1)
    telemetry = args.output / "gpu-health.csv"
    sampler = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,index,temperature.gpu,clocks.sm,utilization.gpu,clocks_throttle_reasons.active",
            "--format=csv",
            "--loop=1",
            f"--filename={telemetry}",
        ]
    )
    try:
        buffers = [
            tuple(
                torch.ones((8192, 8192), device=f"cuda:{gpu}", dtype=torch.float16)
                for _ in range(3)
            )
            for gpu in range(8)
        ]
        start = time.monotonic()
        last_report = start
        while time.monotonic() - start < args.seconds:
            for a, b, out in buffers:
                torch.mm(a, b, out=out)
            for gpu in range(8):
                torch.cuda.synchronize(gpu)
            now = time.monotonic()
            if now - last_report >= 20:
                print(f"[health] {now - start:.0f}s of compute completed", flush=True)
                last_report = now
    finally:
        sampler.terminate()
        sampler.wait(timeout=10)
    devices = {
        gpu: {
            "active_samples": 0,
            "thermal_or_hardware_slowdown_samples": 0,
            "max_temperature_c": 0,
            "active_sm_mhz": [],
        }
        for gpu in range(8)
    }
    for row in csv.reader(telemetry.open()):
        if len(row) != 6 or row[0] == "timestamp":
            continue
        try:
            gpu, temp, clock, util, reason = (
                int(row[1]),
                int(row[2]),
                int(row[3].split()[0]),
                int(row[4].split()[0]),
                int(row[5], 16),
            )
        except ValueError:
            continue
        device = devices[gpu]
        device["max_temperature_c"] = max(device["max_temperature_c"], temp)
        # Normal software power-cap events are not thermal/hardware faults.
        device["thermal_or_hardware_slowdown_samples"] += bool(reason & 0xE8)
        if util >= 80:
            device["active_samples"] += 1
            device["active_sm_mhz"].append(clock)
    passed = all(
        d["active_samples"] >= 20 and not d["thermal_or_hardware_slowdown_samples"]
        for d in devices.values()
    )
    report = {"passed": passed, "seconds": args.seconds, "devices": devices}
    with (args.output / "summary.json").open("x") as destination:
        json.dump(report, destination, indent=2)
        destination.write("\n")
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
