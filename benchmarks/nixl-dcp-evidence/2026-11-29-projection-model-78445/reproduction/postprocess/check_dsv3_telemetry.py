"""Reject an allocation with missing telemetry or observed hardware slowdown."""

import argparse
import csv
import json
from pathlib import Path


def summarize(path):
    devices = {i: {"samples": 0, "max_temperature_c": 0} for i in range(8)}
    faults = []
    with path.open() as source:
        rows = csv.reader(source)
        header = next(rows)
        if len(header) != 7 or header[0] != "timestamp":
            raise ValueError("Unexpected GPU telemetry header")
        for row in rows:
            if len(row) != 7:
                raise ValueError("Malformed GPU telemetry row")
            timestamp, gpu, temperature, _, _, reason, _ = row
            index, value, reasons = int(gpu), int(temperature), int(reason, 16)
            device = devices[index]
            device["samples"] += 1
            device["max_temperature_c"] = max(device["max_temperature_c"], value)
            # Software power caps (0x4) are normal, unlike thermal/hardware flags.
            if reasons & 0xE8:
                faults.append(
                    {
                        "timestamp": timestamp,
                        "gpu": index,
                        "reasons": hex(reasons),
                        "temperature_c": value,
                    }
                )
    return {
        "passed": all(d["samples"] for d in devices.values()) and not faults,
        "scope": "Full-allocation sampled telemetry; normal power caps allowed",
        "devices": devices,
        "faults": faults,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.telemetry)
    with args.output.open("x") as destination:
        json.dump(report, destination, indent=2)
        destination.write("\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
