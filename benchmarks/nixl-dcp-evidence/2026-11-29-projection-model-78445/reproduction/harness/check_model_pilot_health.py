"""Node-pilot telemetry: report software thermals; reject hardware slowdown.

This is a new qualification generation, not a reinterpretation of old runs.
Performance stability and request completion are checked separately.
"""
import argparse
import csv
import json
from pathlib import Path


def summarize(path):
    devices = {i: dict(samples=0, active_samples=0, software_thermal_samples=0,
                      hardware_slowdown_samples=0, max_temperature_c=0,
                      active_clocks_mhz=[]) for i in range(8)}
    with path.open() as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert len(header) == 7 and header[0] == 'timestamp', header
        for row in reader:
            assert len(row) == 7, row
            _, gpu, temperature, clock, utilization, reason, _ = row
            d = devices[int(gpu)]
            flags = int(reason, 16)
            d['samples'] += 1
            d['software_thermal_samples'] += bool(flags & 0x20)
            d['hardware_slowdown_samples'] += bool(flags & 0xC8)
            d['max_temperature_c'] = max(d['max_temperature_c'], int(temperature))
            if int(utilization.split()[0]) >= 80:
                d['active_samples'] += 1
                d['active_clocks_mhz'].append(int(clock.split()[0]))
    return dict(passed=all(d['samples'] >= 20 and d['active_samples'] >= 20
                           and d['hardware_slowdown_samples'] == 0
                           for d in devices.values()),
                scope='Model-pilot full allocation; software thermal and power caps reported, not automatic rejection; hardware mask0xC8 rejected',
                devices=devices)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('telemetry', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    report = summarize(args.telemetry)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)
